from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CHUNK_SIZE = 60
DEFAULT_CHUNK_OVERLAP = 10

LOW_CONFIDENCE = 0.5
MAX_RETRIEVAL_ATTEMPTS = 3
EmbedFn = Callable[[Sequence[str]], "list[np.ndarray]"]
@dataclass(frozen=True)
class Chunk:
	source: str
	ordinal: int
	text: str


@dataclass(frozen=True)
class Retrieved:
	source: str
	ordinal: int
	text: str
	score: float


def format_passages(passages: Sequence[Union[Retrieved, dict]]) -> str:
	def field(passage: Union[Retrieved, dict], name: str) -> str:
		return passage[name] if isinstance(passage, dict) else getattr(passage, name)

	return "\n\n".join(f"[{field(p, 'source')}] {field(p, 'text')}" for p in passages)


def chunk_document(
	text: str,
	*,
	size: int = DEFAULT_CHUNK_SIZE,
	overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
	if overlap >= size:
		raise ValueError(f"overlap ({overlap}) must be smaller than size ({size})")
	words = text.split()
	if not words:
		return []
	step = size - overlap
	chunks: list[str] = []
	for start in range(0, len(words), step):
		window = words[start : start + size]
		if window:
			chunks.append(" ".join(window))
		if start + size >= len(words):
			break
	return chunks


def chunk_corpus(
	docs: dict[str, str],
	*,
	size: int = DEFAULT_CHUNK_SIZE,
	overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
	out: list[Chunk] = []
	for source, text in docs.items():
		for ordinal, piece in enumerate(chunk_document(text, size=size, overlap=overlap)):
			out.append(Chunk(source=source, ordinal=ordinal, text=piece))
	return out


def load_corpus(corpus_dir: Union[str, Path], *, suffix: str = ".md") -> dict[str, str]:
	directory = Path(corpus_dir)
	return {
		path.stem: path.read_text(encoding="utf-8")
		for path in sorted(directory.glob(f"*{suffix}"))
	}


def fastembed_embedder(model_name: str = DEFAULT_MODEL) -> EmbedFn:
	from fastembed import TextEmbedding

	model = TextEmbedding(model_name=model_name)

	def embed(texts: Sequence[str]) -> list[np.ndarray]:
		return [np.asarray(v, dtype=np.float32) for v in model.embed(list(texts))]

	return embed


def _to_blob(vec: np.ndarray) -> bytes:
	return np.asarray(vec, dtype=np.float32).tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
	return np.frombuffer(blob, dtype=np.float32)


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
	if matrix.size == 0:
		return np.empty((0,), dtype=np.float32)
	row_norms = np.linalg.norm(matrix, axis=1)
	query_norm = np.linalg.norm(query)
	safe_rows = np.where(row_norms == 0, 1e-9, row_norms)
	safe_query = query_norm if query_norm else 1e-9
	return (matrix @ query) / (safe_rows * safe_query)


class KnowledgeBase:
	def __init__(self, embed: EmbedFn, *, db_path: Optional[Union[str, Path]] = None):
		self._embed = embed
		self._conn = sqlite3.connect(
			str(db_path) if db_path else ":memory:", check_same_thread=False
		)
		self._conn.execute(
			"CREATE TABLE IF NOT EXISTS chunks ("
			"  id INTEGER PRIMARY KEY,"
			"  source TEXT NOT NULL,"
			"  ordinal INTEGER NOT NULL,"
			"  text TEXT NOT NULL,"
			"  vec BLOB NOT NULL"
			")"
		)
		self._conn.commit()

	def index(self, chunks: Sequence[Chunk]) -> int:
		if not chunks:
			return 0
		vectors = self._embed([c.text for c in chunks])
		if len(vectors) != len(chunks):
			raise ValueError("embedder returned a different number of vectors than chunks")
		self._conn.executemany(
			"INSERT INTO chunks (source, ordinal, text, vec) VALUES (?, ?, ?, ?)",
			[(c.source, c.ordinal, c.text, _to_blob(v)) for c, v in zip(chunks, vectors)],
		)
		self._conn.commit()
		return len(chunks)

	def search(self, query: str, *, k: int = 3) -> list[Retrieved]:
		rows = self._conn.execute("SELECT source, ordinal, text, vec FROM chunks").fetchall()
		if not rows:
			return []
		matrix = np.stack([_from_blob(vec) for _, _, _, vec in rows])
		query_vec = self._embed([query])[0]
		scores = cosine_scores(matrix, query_vec)
		top = np.argsort(-scores)[:k]
		return [
			Retrieved(
				source=rows[i][0],
				ordinal=rows[i][1],
				text=rows[i][2],
				score=float(scores[i]),
			)
			for i in top
		]

	def count(self) -> int:
		return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

	def close(self) -> None:
		self._conn.close()

	@classmethod
	def build(
		cls,
		corpus: Union[str, Path, dict[str, str]],
		embed: EmbedFn,
		*,
		db_path: Optional[Union[str, Path]] = None,
		size: int = DEFAULT_CHUNK_SIZE,
		overlap: int = DEFAULT_CHUNK_OVERLAP,
	) -> "KnowledgeBase":
		docs = corpus if isinstance(corpus, dict) else load_corpus(corpus)
		kb = cls(embed, db_path=db_path)
		kb.index(chunk_corpus(docs, size=size, overlap=overlap))
		return kb
