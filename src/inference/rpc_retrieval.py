"""Train-only RPC CPU FAISS retrieval with per-SKU ranked scores."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray


def normalize_embeddings(embeddings: NDArray[np.float32]) -> NDArray[np.float32]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or 0 in matrix.shape or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty, finite embedding matrix")
    norms = np.linalg.norm(matrix.astype(np.float64), axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Cannot normalize zero embeddings")
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class RankedSkus:
    labels: NDArray[np.int64]
    similarities: NDArray[np.float32]

    @property
    def margin(self) -> NDArray[np.float32]:
        """Margin between distinct SKU classes, regardless of exemplar count."""
        if self.similarities.shape[1] < 2:
            raise ValueError("Margin requires at least two catalog classes")
        return self.similarities[:, 0] - self.similarities[:, 1]


class RpcFaissIndex:
    """An exact cosine-similarity index for offline RPC training exemplars."""

    def __init__(
        self,
        embeddings: NDArray[np.float32],
        labels: NDArray[np.int64],
        *,
        splits: NDArray[np.str_],
        representation: Literal["exemplars", "centroid"] = "exemplars",
    ) -> None:
        matrix = normalize_embeddings(embeddings)
        labels = np.asarray(labels)
        if labels.shape != (len(matrix),) or labels.dtype.kind not in "iu":
            raise ValueError("Each embedding needs one integer RPC category ID")
        if not ((labels >= 0) & (labels < 200)).all():
            raise ValueError("RPC catalog labels must be in 0..199")
        if splits.shape != labels.shape or not (splits == "train").all():
            raise ValueError("RPC gallery requires train-only exemplar provenance")
        if representation not in ("exemplars", "centroid"):
            raise ValueError("Unsupported catalog representation")

        self.classes = np.unique(labels)
        if representation == "centroid":
            matrix = normalize_embeddings(
                np.asarray([matrix[labels == label].mean(axis=0) for label in self.classes])
            )
            labels = self.classes.copy()

        self.labels = labels.astype(np.int64)
        self.dimension = matrix.shape[1]
        self._faiss = importlib.import_module("faiss")
        self._index = self._faiss.IndexFlatIP(self.dimension)
        self._index.add(matrix)

    def search(
        self,
        embeddings: NDArray[np.float32],
        *,
        top_k: int = 5,
        top_m: int = 1,
        class_text_scores: NDArray[np.float32] | None = None,
        image_weight: float = 1.0,
    ) -> RankedSkus:
        """Rank distinct classes by mean of their best m exemplar similarities."""
        if top_k < 1 or top_m < 1:
            raise ValueError("top_k and top_m must be positive")
        matrix = normalize_embeddings(embeddings)
        if matrix.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension differs from catalog")
        if not 0 <= image_weight <= 1:
            raise ValueError("Image weight must be in [0, 1]")
        if class_text_scores is None and image_weight != 1:
            raise ValueError("Text scores required for fusion")
        if class_text_scores is not None and (
            class_text_scores.shape != (len(matrix), len(self.classes))
            or not np.isfinite(class_text_scores).all()
            or (np.abs(class_text_scores) > 1.00001).any()
        ):
            raise ValueError("Invalid class text similarity matrix")
        num_classes = min(top_k, len(self.classes))
        ranked_labels = np.empty((len(matrix), num_classes), dtype=np.int64)
        ranked_scores = np.empty((len(matrix), num_classes), dtype=np.float32)
        # Bound temporary search memory for large RPC galleries. Exact class
        # aggregation requires considering every exemplar, not just top-k hits.
        batch_size = max(1, min(128, 1_000_000 // len(self.labels)))
        for start in range(0, len(matrix), batch_size):
            distances, indices = self._index.search(
                matrix[start : start + batch_size], len(self.labels)
            )
            for offset, (scores, neighbors) in enumerate(zip(distances, indices, strict=True)):
                neighbor_labels = self.labels[neighbors]
                grouped = np.argsort(neighbor_labels, kind="stable")
                grouped_labels = neighbor_labels[grouped]
                _, starts, counts = np.unique(grouped_labels, return_index=True, return_counts=True)
                within_class = np.arange(len(grouped)) - np.repeat(starts, counts)
                selected = within_class < top_m
                sums = np.bincount(
                    grouped_labels[selected], weights=scores[grouped[selected]], minlength=200
                )
                class_scores = (sums[self.classes] / np.minimum(counts, top_m)).astype(np.float32)
                if class_text_scores is not None:
                    class_scores = (
                        image_weight * class_scores
                        + (1 - image_weight) * class_text_scores[start + offset]
                    )
                order = np.argsort(-class_scores, kind="stable")[:num_classes]
                ranked_labels[start + offset] = self.classes[order]
                ranked_scores[start + offset] = class_scores[order]
        return RankedSkus(ranked_labels, ranked_scores)

    def save(self, index_path: Path, label_path: Path) -> None:
        """Persist index and aligned labels for private artifact storage."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(index_path))
        np.save(label_path, self.labels, allow_pickle=False)
