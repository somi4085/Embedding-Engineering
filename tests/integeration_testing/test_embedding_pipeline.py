
import pytest
import torch

from src.embeddings.embedding_matrix import EmbeddingMatrix
from src.embeddings.embedding_pooling import EmbeddingPooling


@pytest.fixture
def embedding_pipeline():
    embedding_matrix = EmbeddingMatrix(
        vocab_size=10,
        embedding_dim=4,
        padding_idx=0
    )

    pooling = EmbeddingPooling()

    return embedding_matrix, pooling


def test_embedding_matrix_to_mean_pooling(embedding_pipeline):
    embedding_matrix, pooling = embedding_pipeline

    token_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    embeddings = embedding_matrix(token_ids)

    pooled_embeddings = pooling.mean_pooling(embeddings)

    assert embeddings.shape == (2, 3, 4)
    assert pooled_embeddings.shape == (2, 4)


def test_embedding_pipeline_output_is_finite(embedding_pipeline):
    embedding_matrix, pooling = embedding_pipeline

    token_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled_embeddings = pooling.mean_pooling(embeddings)

    assert torch.isfinite(embeddings).all()
    assert torch.isfinite(pooled_embeddings).all()


def test_embedding_pipeline_preserves_batch_size(embedding_pipeline):
    embedding_matrix, pooling = embedding_pipeline

    token_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    embeddings = embedding_matrix(token_ids)
    pooled_embeddings = pooling.mean_pooling(embeddings)

    assert pooled_embeddings.shape[0] == token_ids.shape[0]

