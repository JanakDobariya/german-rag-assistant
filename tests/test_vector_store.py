import math

from src.vector_store import as_passage, as_query, l2_to_cosine


def test_e5_prefixes():
    assert as_query("Frage") == "query: Frage"
    assert as_passage("Text") == "passage: Text"


def test_l2_to_cosine_for_unit_vectors():
    assert l2_to_cosine(0.0) == 1.0  # identical vectors
    assert math.isclose(l2_to_cosine(2.0), 0.0)  # orthogonal vectors
    assert math.isclose(l2_to_cosine(4.0), -1.0)  # opposite vectors


def test_mean_pool_ignores_padding_and_normalizes():
    import numpy as np

    from src.embeddings import mean_pool_and_normalize

    hidden = np.array([[[1.0, 0.0], [3.0, 0.0], [100.0, 100.0]]])  # last token is padding
    mask = np.array([[1, 1, 0]])
    pooled = mean_pool_and_normalize(hidden, mask)
    assert np.allclose(pooled, [[1.0, 0.0]])  # mean of first two = (2, 0) -> length 1
