"""Low-level vector helpers shared by every feature that stores embeddings.

Knows only numpy arrays and bytes, nothing about knowledge bases or memory.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def to_blob(vec: np.ndarray | Sequence[float]) -> bytes:
	"""Serialise a vector as float32 bytes for a SQLite BLOB column."""
	return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
	"""Inverse of to_blob: float32 bytes back to a 1-D array."""
	return np.frombuffer(blob, dtype=np.float32)


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
	"""Cosine similarity of `query` (d,) against every row of `matrix` (n, d) -> (n,)."""
	if matrix.size == 0:
		return np.empty((0,), dtype=np.float32)
	row_norms = np.linalg.norm(matrix, axis=1)
	query_norm = np.linalg.norm(query)
	safe_rows = np.where(row_norms == 0, 1e-9, row_norms)
	safe_query = query_norm if query_norm else 1e-9
	return (matrix @ query) / (safe_rows * safe_query)
