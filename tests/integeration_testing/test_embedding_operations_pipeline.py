
import pytest
import torch

from src.embeddings.embedding_matrix import EmbeddingMatrix
from src.embeddings.embedding_pooling import EmbeddingPooling
from src.embeddings.embedding_operations import EmbeddingOperations


@pytest.fixture
def operations_pipeline():
    embedding_matrix = EmbeddingMatrix(
        vocab_size=10,
        embedding_dim=4
    )

    weights = torch.arange(40, dtype=torch.float32).reshape(10, 4)

    embedding_matrix.load_pretrained_embeddings(weights)

    pooling = EmbeddingPooling()
    operations = EmbeddingOperations()

    return embedding_matrix, pooling, operations


def test_embedding_pooling_and_scaling(operations_pipeline):
    embedding_matrix, pooling, operations = operations_pipeline

    token_ids = torch.tensor([[1, 2, 3]])

    embeddings = embedding_matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    result = operations.scale_embedding(pooled, 2.0)

    expected = torch.tensor([[16.0, 18.0, 20.0, 22.0]])

    assert torch.allclose(result, expected)


def test_embedding_addition_after_pooling(operations_pipeline):
    embedding_matrix, pooling, operations = operations_pipeline

    token_ids = torch.tensor([
        [1, 2],
        [3, 4]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    result = operations.add_embeddings(pooled[0], pooled[1])

    expected = torch.tensor([20.0, 22.0, 24.0, 26.0])

    assert torch.allclose(result, expected)


def test_embedding_subtraction_after_pooling(operations_pipeline):
    embedding_matrix, pooling, operations = operations_pipeline

    token_ids = torch.tensor([
        [1, 2],
        [3, 4]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    result = operations.subtract_embeddings(pooled[1], pooled[0])

    expected = torch.tensor([8.0, 8.0, 8.0, 8.0])

    assert torch.allclose(result, expected)


def test_average_of_pooled_embeddings(operations_pipeline):
    embedding_matrix, pooling, operations = operations_pipeline

    token_ids = torch.tensor([
        [1, 2],
        [3, 4]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    result = operations.average_embeddings(pooled)

    expected = torch.tensor([10.0, 11.0, 12.0, 13.0])

    assert torch.allclose(result, expected)


def test_final_embedding_shape(operations_pipeline):
    embedding_matrix, pooling, operations = operations_pipeline

    token_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)
    result = operations.scale_embedding(pooled, 0.5)

    assert result.shape == (2, 4)
    assert torch.isfinite(result).all()
