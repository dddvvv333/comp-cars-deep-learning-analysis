"""Lightweight cosine-similarity nearest-neighbor index for embeddings."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.utils.io_utils import load_embedding_array

__all__ = ["EmbeddingIndex", "RetrievalMatch"]


@dataclass
class RetrievalMatch:
    """A single nearest-neighbor retrieval result."""

    index: int
    class_name: str
    score: float
    image_paths: list[str] = field(default_factory=list)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2-D float32 array without dividing by zero."""
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized: np.ndarray = arr / safe_norms
    return normalized


class EmbeddingIndex:
    """NumPy cosine-similarity index over Stage 1 or Stage 2 embeddings."""

    def __init__(
        self,
        embeddings: np.ndarray,
        *,
        labels: np.ndarray | None = None,
        class_names: Sequence[str] | None = None,
        samples: Sequence[Any] | None = None,
        backend: Literal["auto", "numpy", "faiss"] = "auto",
    ) -> None:
        """Initialize the normalized embedding index.

        Args:
            embeddings: 2-D embedding matrix of shape ``(N, D)``.
            labels: Optional integer label array of shape ``(N,)``.
            class_names: Optional ordered list mapping label IDs to names.
            samples: Optional serialized ``split_metadata.json`` samples list.
            backend: Search backend (``"auto"``, ``"numpy"``, or ``"faiss"``).

        Raises:
            ValueError: If ``embeddings`` is not 2-D or empty, or ``backend``
                is invalid.
            ImportError: If ``backend="faiss"`` and ``faiss`` is not installed.
        """
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(
                f"Expected non-empty 2-D embeddings array, got shape {arr.shape}"
            )
        if backend not in ("auto", "numpy", "faiss"):
            raise ValueError(
                f"Unsupported backend '{backend}'. "
                "Expected 'auto', 'numpy', or 'faiss'."
            )
        self.embeddings = _l2_normalize(arr)
        self.labels = np.asarray(labels, dtype=np.int64) if labels is not None else None
        self.class_names = list(class_names) if class_names is not None else None
        self.samples = list(samples) if samples is not None else None
        self._faiss_index: Any = None
        self.backend: str = "numpy"
        if backend in ("auto", "faiss"):
            try:
                import faiss  # type: ignore[import-not-found]

                idx = faiss.IndexFlatIP(int(self.embeddings.shape[1]))
                idx.add(np.ascontiguousarray(self.embeddings, dtype=np.float32))
                self._faiss_index = idx
                self.backend = "faiss"
            except ImportError as exc:
                if backend == "faiss":
                    raise ImportError("faiss is required when backend='faiss'") from exc

    @classmethod
    def from_experiment_dir(
        cls,
        experiment_dir: str | Path,
        *,
        phase: str = "finetuned",
        backend: Literal["auto", "numpy", "faiss"] = "auto",
    ) -> EmbeddingIndex:
        """Load an ``EmbeddingIndex`` from a Stage 1 or Stage 2 directory.

        Args:
            experiment_dir: Directory containing ``{phase}_embeddings.npy`` (or
                legacy ``.pt``) and optional ``labels.npy`` /
                ``split_metadata.json``.
            phase: Either ``"finetuned"`` or ``"baseline"``.
            backend: Search backend (``"auto"``, ``"numpy"``, or ``"faiss"``).

        Returns:
            Populated :class:`EmbeddingIndex`.

        Raises:
            FileNotFoundError: If no embedding file exists for ``phase``.
        """
        exp_dir = Path(experiment_dir)
        emb_path: Path | None = None
        for suffix in (".npy", ".pt"):
            candidate = exp_dir / f"{phase}_embeddings{suffix}"
            if candidate.exists():
                emb_path = candidate
                break
        if emb_path is None:
            raise FileNotFoundError(
                f"No {phase}_embeddings (.npy or .pt) found in {exp_dir}"
            )

        embeddings = load_embedding_array(emb_path, np.float32)
        labels_path = exp_dir / "labels.npy"
        labels = np.load(labels_path) if labels_path.exists() else None

        class_names: list[str] | None = None
        samples: list[Any] | None = None
        meta_path = exp_dir / "split_metadata.json"
        if meta_path.exists():
            meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("class_names"), list):
                class_names = [str(c) for c in meta["class_names"]]
            if isinstance(meta.get("samples"), list):
                samples = meta["samples"]

        return cls(
            embeddings,
            labels=labels,
            class_names=class_names,
            samples=samples,
            backend=backend,
        )

    def _describe_index(self, idx: int) -> tuple[str, list[str]]:
        """Return ``(class_name, image_paths)`` for row ``idx``."""
        image_paths: list[str] = []
        class_name = f"sample_{idx}"

        if self.samples is not None and 0 <= idx < len(self.samples):
            entry = self.samples[idx]
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                class_name = str(entry[0])
                raw_paths = entry[1]
                if isinstance(raw_paths, list):
                    image_paths = [str(p) for p in raw_paths]
                elif isinstance(raw_paths, str):
                    image_paths = [raw_paths]
                return class_name, image_paths

        if self.labels is not None and 0 <= idx < len(self.labels):
            label_id = int(self.labels[idx])
            if self.class_names is not None and 0 <= label_id < len(self.class_names):
                class_name = self.class_names[label_id]
            else:
                class_name = f"class_{label_id}"

        return class_name, image_paths

    def query_vector(
        self,
        vector: np.ndarray,
        top_k: int = 5,
        *,
        exclude_index: int | None = None,
    ) -> list[RetrievalMatch]:
        """Retrieve top-K nearest neighbors by cosine similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0.")
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query dimension {query.shape[1]} does not match index "
                f"dimension {self.embeddings.shape[1]}."
            )
        norm_query = _l2_normalize(query)[0]
        k = min(top_k, self.embeddings.shape[0])
        if exclude_index is not None and self.embeddings.shape[0] > 1:
            k = min(k, self.embeddings.shape[0] - 1)

        if self._faiss_index is not None:
            search_k = min(
                self.embeddings.shape[0],
                top_k + (1 if exclude_index is not None else 0),
            )
            scores_arr, indices_arr = self._faiss_index.search(
                np.ascontiguousarray(norm_query.reshape(1, -1), dtype=np.float32),
                search_k,
            )
            matches: list[RetrievalMatch] = []
            for raw_score, raw_idx in zip(scores_arr[0], indices_arr[0], strict=False):
                idx = int(raw_idx)
                if idx < 0 or (exclude_index is not None and idx == exclude_index):
                    continue
                class_name, image_paths = self._describe_index(idx)
                matches.append(
                    RetrievalMatch(
                        index=idx,
                        class_name=class_name,
                        score=float(raw_score),
                        image_paths=image_paths,
                    )
                )
                if len(matches) >= k:
                    break
            return matches

        scores = self.embeddings @ norm_query
        if exclude_index is not None and 0 <= exclude_index < len(scores):
            scores = scores.copy()
            scores[exclude_index] = -np.inf

        top_indices = np.argsort(scores)[::-1][:k]

        matches = []
        for raw_idx in top_indices:
            idx = int(raw_idx)
            class_name, image_paths = self._describe_index(idx)
            matches.append(
                RetrievalMatch(
                    index=idx,
                    class_name=class_name,
                    score=float(scores[idx]),
                    image_paths=image_paths,
                )
            )
        return matches

    def query_sample(
        self,
        sample_index: int,
        top_k: int = 5,
    ) -> list[RetrievalMatch]:
        """Retrieve top-K nearest neighbors for an indexed sample (self-excluded)."""
        if not (0 <= sample_index < self.embeddings.shape[0]):
            raise IndexError(
                f"sample_index {sample_index} out of range "
                f"[0, {self.embeddings.shape[0]})."
            )
        return self.query_vector(
            self.embeddings[sample_index],
            top_k=top_k,
            exclude_index=sample_index,
        )
