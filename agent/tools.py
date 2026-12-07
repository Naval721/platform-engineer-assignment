"""Search tools: Tavily web search and local ChromaDB RAG search."""

from __future__ import annotations

import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Callable

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings as ChromaSettings
from openai import OpenAI
from tavily import TavilyClient

from agent.config import Settings, get_settings
from agent.llm import build_openai_client
from agent.schemas import Source


class ToolExecutionError(RuntimeError):
    """Raised on tool timeout, upstream failure, or malformed payload."""


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight feature-hashing embeddings (words, bigrams, char 3-grams).

    Used by default so local RAG runs without external API calls or model downloads.
    """

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @staticmethod
    def name() -> str:
        return "local_hash_embeddings"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self._dim}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "LocalHashEmbeddingFunction":
        return cls(dim=int(config.get("dim", 512)))

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vec = [0.0] * self._dim
            tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
            features: list[tuple[str, float]] = []
            for tok in tokens:
                features.append((f"w:{tok}", 1.5))
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        features.append((f"c:{tok[i : i + 3]}", 0.5))
            for i in range(len(tokens) - 1):
                features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.2))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little")
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[h % self._dim] += sign * weight

            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class OpenAIEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB embedding wrapper for OpenAI's embeddings endpoint."""

    def __init__(self, client: OpenAI, model: str = "text-embedding-3-small") -> None:
        self._client = client
        self._model = model

    @staticmethod
    def name() -> str:
        return "openai_custom_embeddings"

    def get_config(self) -> dict[str, Any]:
        return {"model": self._model}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "OpenAIEmbeddingFunction":
        cfg = get_settings()
        return cls(
            client=build_openai_client(cfg),
            model=str(config.get("model", cfg.embedding_model)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        texts = [t.strip() or " " for t in input]
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in resp.data]


def _run_with_timeout(fn: Callable[[], Any], timeout_s: float, label: str) -> Any:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeoutError as exc:
        raise ToolExecutionError(f"{label} timed out after {timeout_s:.1f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def web_search(
    query: str,
    *,
    max_results: int = 5,
    settings: Settings | None = None,
    tavily_client: TavilyClient | None = None,
    simulate_failure: str | None = None,
) -> list[Source]:
    """Run Tavily web search and map valid entries into Source objects."""
    if simulate_failure == "timeout":
        raise ToolExecutionError("web_search timed out (simulated failure)")
    if simulate_failure == "malformed":
        raw_response: Any = {"unexpected_key": "corrupted payload"}
    elif simulate_failure == "error":
        raise ToolExecutionError("web_search upstream 503 service unavailable (simulated)")
    else:
        cfg = settings or get_settings()
        if not cfg.tavily_api_key and tavily_client is None:
            raise ToolExecutionError("TAVILY_API_KEY is missing in environment.")

        client = tavily_client or TavilyClient(api_key=cfg.tavily_api_key)

        def _call() -> Any:
            return client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
            )

        try:
            raw_response = _run_with_timeout(_call, cfg.tool_timeout_s, "web_search")
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"web_search failed: {exc}") from exc

    if not isinstance(raw_response, dict) or "results" not in raw_response:
        raise ToolExecutionError(
            f"Malformed web_search response: expected dict with 'results', got {type(raw_response).__name__}"
        )

    results = raw_response.get("results")
    if not isinstance(results, list):
        raise ToolExecutionError("Malformed web_search response: 'results' is not a list")

    sources: list[Source] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip() or "Untitled Web Result"
        snippet = str(item.get("content") or item.get("snippet") or "").strip()
        if not url or not snippet:
            continue
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        sources.append(
            Source(
                title=title,
                url=url,
                snippet=snippet,
                score=max(0.0, min(1.0, score)),
                tool="web_search",
            )
        )
    return sources


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    """Break an oversized block on line breaks or word boundaries, never mid-word."""
    if len(text) <= max_chars:
        return [text]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    parts: list[str] = []
    buf = ""
    for line in lines:
        if len(line) > max_chars:
            words = line.split()
            word_buf = ""
            if buf and len(buf) < max_chars // 2:
                prefix = f"{buf}\n\n" if buf.startswith("#") else f"{buf}\n"
                word_buf = prefix
                buf = ""
            elif buf:
                parts.append(buf)
                buf = ""
            for w in words:
                sep = "" if (not word_buf or word_buf.endswith("\n")) else " "
                candidate = f"{word_buf}{sep}{w}"
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf.strip():
                        parts.append(word_buf.strip())
                    word_buf = w
            if word_buf.strip():
                buf = word_buf.strip()
        elif not buf:
            buf = line
        elif len(buf) + len(line) + 1 <= max_chars:
            buf = f"{buf}\n{line}"
        else:
            parts.append(buf)
            buf = line
    if buf:
        parts.append(buf)
    return parts


def _tail_on_word_boundary(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text
    raw_tail = text[-overlap_chars:]
    # Advance past the first space so overlap never begins mid-word.
    first_space = raw_tail.find(" ")
    if first_space != -1 and first_space + 1 < len(raw_tail):
        return raw_tail[first_space + 1 :].strip()
    return raw_tail.strip()


def _chunk_text(text: str, max_chars: int = 750, overlap_chars: int = 100) -> list[str]:
    """Split markdown into overlapping chunks without stranding headings or cutting mid-word."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not raw_paras:
        return []

    # Attach short standalone headings to the following paragraph so they don't become empty chunks.
    merged_paras: list[str] = []
    i = 0
    while i < len(raw_paras):
        para = raw_paras[i]
        is_short_heading = para.startswith("#") and "\n" not in para and len(para) < 120
        if is_short_heading and i + 1 < len(raw_paras):
            merged_paras.append(f"{para}\n\n{raw_paras[i + 1]}")
            i += 2
        else:
            merged_paras.append(para)
            i += 1

    units: list[str] = []
    for para in merged_paras:
        units.extend(_split_long_unit(para, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + len(unit) + 2 <= max_chars:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            tail = _tail_on_word_boundary(current, overlap_chars)
            if tail and len(tail) + len(unit) + 1 <= max_chars:
                current = f"{tail}\n{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def _extract_doc_title(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
    return path.stem.replace("_", " ").replace("-", " ").title()


def _get_chroma_collection(
    cfg: Settings,
    embedding_fn: EmbeddingFunction[Documents] | None = None,
) -> chromadb.Collection:
    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(
        path=str(cfg.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    if embedding_fn is None:
        if cfg.embedding_provider == "openai":
            if not cfg.openai_api_key:
                raise ToolExecutionError("OPENAI_API_KEY is missing for OpenAI embeddings.")
            embedding_fn = OpenAIEmbeddingFunction(build_openai_client(cfg), model=cfg.embedding_model)
        else:
            embedding_fn = LocalHashEmbeddingFunction()

    collection_name = "research_docs_openai" if cfg.embedding_provider == "openai" else "research_docs_local"
    return chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def _compute_docs_hash(files: list[Path], root: Path) -> str:
    hasher = hashlib.sha256()
    for p in files:
        hasher.update(p.relative_to(root).as_posix().encode("utf-8"))
        hasher.update(p.read_bytes())
    return hasher.hexdigest()


def ingest_docs(
    *,
    settings: Settings | None = None,
    embedding_fn: EmbeddingFunction[Documents] | None = None,
    force_reindex: bool = False,
) -> int:
    """Ingest .md and .txt files from data/docs into ChromaDB, skipping unchanged files."""
    cfg = settings or get_settings()
    if not cfg.docs_dir.exists():
        return 0

    files = sorted(
        p for p in cfg.docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        return 0

    collection = _get_chroma_collection(cfg, embedding_fn=embedding_fn)
    manifest_path = cfg.chroma_dir / f"ingest_manifest_{collection.name}.sha256"
    current_hash = _compute_docs_hash(files, cfg.docs_dir)

    if not force_reindex and collection.count() > 0:
        if manifest_path.exists() and manifest_path.read_text(encoding="utf-8").strip() == current_hash:
            return collection.count()

    if collection.count() > 0:
        existing = collection.get()
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for file_path in files:
        text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        title = _extract_doc_title(file_path, text)
        rel_path = file_path.relative_to(cfg.docs_dir).as_posix()
        for idx, chunk in enumerate(_chunk_text(text)):
            chunk_id = hashlib.sha256(f"{rel_path}:{idx}:{chunk[:80]}".encode("utf-8")).hexdigest()[:24]
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({"title": title, "source": rel_path, "chunk_index": idx})

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        manifest_path.write_text(current_hash, encoding="utf-8")

    return len(ids)


def rag_search(
    query: str,
    *,
    top_k: int = 4,
    settings: Settings | None = None,
    embedding_fn: EmbeddingFunction[Documents] | None = None,
    simulate_failure: str | None = None,
) -> list[Source]:
    """Query the local ChromaDB index and return normalized Source objects."""
    if simulate_failure == "timeout":
        raise ToolExecutionError("rag_search timed out (simulated failure)")
    if simulate_failure == "error":
        raise ToolExecutionError("rag_search vector store error (simulated)")
    if simulate_failure == "malformed":
        raw: Any = {"unexpected": "corrupted chroma payload"}
    elif simulate_failure is not None:
        raise ToolExecutionError(f"Unsupported simulated failure mode for rag_search: {simulate_failure}")
    else:
        cfg = settings or get_settings()
        try:
            ingest_docs(settings=cfg, embedding_fn=embedding_fn)
            collection = _get_chroma_collection(cfg, embedding_fn=embedding_fn)
            count = collection.count()
            if count == 0:
                return []

            n_results = min(top_k, count)

            def _query() -> Any:
                return collection.query(
                    query_texts=[query],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances"],
                )

            raw = _run_with_timeout(_query, cfg.tool_timeout_s, "rag_search")
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"rag_search failed: {exc}") from exc

    if not isinstance(raw, dict) or not all(k in raw for k in ("documents", "metadatas", "distances")):
        raise ToolExecutionError("Malformed rag_search response: missing expected Chroma fields")
    cfg = settings or get_settings()

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    using_local_hash = embedding_fn is None and cfg.embedding_provider != "openai"
    sources: list[Source] = []
    for doc, meta, dist in zip(docs, metas, dists):
        if not doc or not isinstance(meta, dict):
            continue
        # Sparse hashed vectors yield lower raw cosines (~0.20-0.46) than dense neural embeddings.
        # Scaling by 2.0 aligns relevant hits with the 0.35 filter cutoff while leaving off-topic hits (<0.16) below it.
        raw_sim = max(0.0, min(1.0, 1.0 - float(dist)))
        score = min(0.92, raw_sim * 2.0) if using_local_hash else raw_sim
        rel_path = str(meta.get("source", "local_doc"))
        chunk_idx = meta.get("chunk_index", 0)
        title = str(meta.get("title") or rel_path)
        sources.append(
            Source(
                title=f"{title} (Internal KB)",
                url=f"local://{rel_path}#chunk-{chunk_idx}",
                snippet=str(doc).strip(),
                score=round(score, 4),
                tool="rag_search",
            )
        )
    return sources
