import numpy as np
import pytest
from src.inference.rpc_retrieval import RpcFaissIndex, normalize_embeddings


def test_rejects_non_train_gallery_and_invalid_embeddings() -> None:
    with pytest.raises(ValueError, match="train-only"):
        RpcFaissIndex(
            np.eye(2, dtype=np.float32), np.array([0, 1]), splits=np.array(["train", "val"])
        )
    with pytest.raises(ValueError, match="zero embeddings"):
        normalize_embeddings(np.zeros((1, 2), dtype=np.float32))


def test_faiss_ranks_distinct_skus_and_saves_index(tmp_path) -> None:
    pytest.importorskip("faiss")
    gallery = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    index = RpcFaissIndex(gallery, np.array([0, 0, 1]), splits=np.array(["train"] * 3))
    ranked = index.search(np.array([[1, 0]], dtype=np.float32), top_k=2, top_m=2)
    np.testing.assert_array_equal(ranked.labels, [[0, 1]])
    np.testing.assert_allclose(ranked.margin, [1.0])
    index.save(tmp_path / "rpc.faiss", tmp_path / "labels.npy")
    assert (tmp_path / "rpc.faiss").is_file()
    np.testing.assert_array_equal(np.load(tmp_path / "labels.npy"), [0, 0, 1])
