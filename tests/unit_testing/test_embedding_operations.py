
import pytest
import torch

from src.embeddings.embedding_operations import EmbeddingOperations


@pytest.fixture
def operations():
    return EmbeddingOperations()


def test_add_embeddings(operations):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([4.0, 5.0, 6.0])

    result = operations.add_embeddings(embedding_a, embedding_b)

    expected = torch.tensor([5.0, 7.0, 9.0])

    assert torch.equal(result, expected)


def test_add_embeddings_with_negative_values(operations):
    embedding_a = torch.tensor([-1.0, 2.0, -3.0])
    embedding_b = torch.tensor([4.0, -5.0, 6.0])

    result = operations.add_embeddings(embedding_a, embedding_b)

    expected = torch.tensor([3.0, -3.0, 3.0])

    assert torch.equal(result, expected)


def test_subtract_embeddings(operations):
    embedding_a = torch.tensor([5.0, 7.0, 9.0])
    embedding_b = torch.tensor([1.0, 2.0, 3.0])

    result = operations.subtract_embeddings(embedding_a, embedding_b)

    expected = torch.tensor([4.0, 5.0, 6.0])

    assert torch.equal(result, expected)


def test_subtract_embeddings_with_negative_values(operations):
    embedding_a = torch.tensor([1.0, 2.0, 3.0])
    embedding_b = torch.tensor([4.0, 5.0, 6.0])

    result = operations.subtract_embeddings(embedding_a, embedding_b)

    expected = torch.tensor([-3.0, -3.0, -3.0])

    assert torch.equal(result, expected)


def test_scale_embedding(operations):
    embedding = torch.tensor([1.0, 2.0, 3.0])

    result = operations.scale_embedding(embedding, 2.0)

    expected = torch.tensor([2.0, 4.0, 6.0])

    assert torch.equal(result, expected)


def test_scale_embedding_with_zero(operations):
    embedding = torch.tensor([1.0, 2.0, 3.0])

    result = operations.scale_embedding(embedding, 0.0)

    expected = torch.zeros(3)

    assert torch.equal(result, expected)


def test_scale_embedding_with_negative_scalar(operations):
    embedding = torch.tensor([1.0, 2.0, 3.0])

    result = operations.scale_embedding(embedding, -2.0)

    expected = torch.tensor([-2.0, -4.0, -6.0])

    assert torch.equal(result, expected)


def test_average_embeddings(operations):
    embeddings = torch.tensor([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0]
    ])

    result = operations.average_embeddings(embeddings)

    expected = torch.tensor([4.0, 5.0, 6.0])

    assert torch.equal(result, expected)


def test_average_embeddings_single_vector(operations):
    embeddings = torch.tensor([
        [2.0, 4.0, 6.0]
    ])

    result = operations.average_embeddings(embeddings)

    expected = torch.tensor([2.0, 4.0, 6.0])

    assert torch.equal(result, expected)


def test_average_embeddings_with_negative_values(operations):
    embeddings = torch.tensor([
        [-1.0, 2.0, -3.0],
        [3.0, 4.0, 5.0]
    ])

    result = operations.average_embeddings(embeddings)

    expected = torch.tensor([1.0, 3.0, 1.0])

    assert torch.equal(result, expected)


def test_add_embeddings_shape_mismatch(operations):
    embedding_a = torch.randn(3)
    embedding_b = torch.randn(4)

    with pytest.raises(RuntimeError):
        operations.add_embeddings(embedding_a, embedding_b)


def test_subtract_embeddings_shape_mismatch(operations):
    embedding_a = torch.randn(3)
    embedding_b = torch.randn(4)

    with pytest.raises(RuntimeError):
        operations.subtract_embeddings(embedding_a, embedding_b)
