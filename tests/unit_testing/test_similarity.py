
import pytest
import torch

from src.embeddings.similarity import EmbeddingSimilarity


@pytest.fixture
def similarity():
    return EmbeddingSimilarity()


def test_cosine_similarity_identical_vectors(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([1.0, 2.0, 3.0])

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(1.0))


def test_cosine_similarity_opposite_vectors(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([-1.0, -2.0, -3.0])

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(-1.0))


def test_cosine_similarity_orthogonal_vectors(similarity):
    embedding_a = torch.tensor([1.0, 0.0, 0.0])
    embedding_b = torch.tensor([0.0, 1.0, 0.0])

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(0.0), atol=1e-6)


def test_cosine_similarity_zero_vector(similarity):
    embedding_a = torch.tensor([0.0, 0.0, 0.0])
    embedding_b = torch.tensor([1.0, 2.0, 3.0])

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(0.0))


def test_cosine_similarity_batch(similarity):
    embedding_a = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 2.0, 3.0]
    ])

    embedding_b = torch.tensor([
        [1.0, 0.0, 0.0],
        [-1.0, -2.0, -3.0]
    ])

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    expected = torch.tensor([1.0, -1.0])

    assert torch.allclose(result, expected)


def test_dot_product(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([4.0, 5.0, 6.0])

    result = similarity.dot_product(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(32.0))


def test_dot_product_orthogonal_vectors(similarity):
    embedding_a = torch.tensor([1.0, 0.0, 0.0])
    embedding_b = torch.tensor([0.0, 1.0, 0.0])

    result = similarity.dot_product(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(0.0))


def test_dot_product_batch(similarity):
    embedding_a = torch.tensor([
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 4.0]
    ])

    embedding_b = torch.tensor([
        [4.0, 5.0, 6.0],
        [1.0, 2.0, 3.0]
    ])

    result = similarity.dot_product(embedding_a, embedding_b)

    expected = torch.tensor([32.0, 20.0])

    assert torch.allclose(result, expected)


def test_euclidean_distance(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([4.0, 6.0, 3.0])

    result = similarity.euclidean_distance(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(5.0))


def test_euclidean_distance_identical_vectors(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([1.0, 2.0, 3.0])

    result = similarity.euclidean_distance(embedding_a, embedding_b)

    assert torch.allclose(result, torch.tensor(0.0))


def test_euclidean_distance_opposite_vectors(similarity):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([-1.0, -2.0, -3.0])

    result = similarity.euclidean_distance(embedding_a, embedding_b)

    expected = torch.sqrt(torch.tensor(56.0))

    assert torch.allclose(result, expected)


def test_euclidean_distance_batch(similarity):
    embedding_a = torch.tensor([
        [1.0, 2.0, 3.0],
        [1.0, 1.0, 1.0]
    ])

    embedding_b = torch.tensor([
        [4.0, 6.0, 3.0],
        [1.0, 1.0, 1.0]
    ])

    result = similarity.euclidean_distance(embedding_a, embedding_b)

    expected = torch.tensor([5.0, 0.0])

    assert torch.allclose(result, expected)


def test_cosine_similarity_shape_mismatch(similarity):
    embedding_a = torch.randn(3)
    embedding_b = torch.randn(4)

    with pytest.raises(RuntimeError):
        similarity.cosine_similarity(embedding_a, embedding_b)


def test_dot_product_shape_mismatch(similarity):
    embedding_a = torch.randn(3)
    embedding_b = torch.randn(4)

    with pytest.raises(RuntimeError):
        similarity.dot_product(embedding_a, embedding_b)


def test_euclidean_distance_shape_mismatch(similarity):
    embedding_a = torch.randn(3)
    embedding_b = torch.randn(4)

    with pytest.raises(RuntimeError):
        similarity.euclidean_distance(embedding_a, embedding_b)


def test_cosine_similarity_normalized_identical_vectors():

    similarity = EmbeddingSimilarity()

    embedding_a = torch.tensor([[1.0, 0.0]])
    embedding_b = torch.tensor([[1.0, 0.0]])

    result = similarity.cosine_similarity_normalized(
        embedding_a,
        embedding_b
    )

    assert torch.allclose(result, torch.tensor([1.0]))


def test_cosine_similarity_normalized_orthogonal_vectors():

    similarity = EmbeddingSimilarity()

    embedding_a = torch.tensor([[1.0, 0.0]])
    embedding_b = torch.tensor([[0.0, 1.0]])

    result = similarity.cosine_similarity_normalized(
        embedding_a,
        embedding_b
    )

    assert torch.allclose(result, torch.tensor([0.0]))


def test_cosine_similarity_normalized_opposite_vectors():

    similarity = EmbeddingSimilarity()

    embedding_a = torch.tensor([[1.0, 0.0]])
    embedding_b = torch.tensor([[-1.0, 0.0]])

    result = similarity.cosine_similarity_normalized(
        embedding_a,
        embedding_b
    )

    assert torch.allclose(result, torch.tensor([-1.0]))


def test_cosine_similarity_normalized_shape_mismatch():

    similarity = EmbeddingSimilarity()

    embedding_a = torch.tensor([[1.0, 0.0]])
    embedding_b = torch.tensor([[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError):
        similarity.cosine_similarity_normalized(
            embedding_a,
            embedding_b
        )
