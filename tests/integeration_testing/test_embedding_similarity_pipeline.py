
import pytest
import torch

from src.embeddings.embedding_matrix import EmbeddingMatrix
from src.embeddings.similarity import EmbeddingSimilarity


@pytest.fixture
def embedding_similarity_pipeline():
    embedding_matrix = EmbeddingMatrix(
        vocab_size=4,
        embedding_dim=3
    )

    pretrained_weights = torch.tensor([
        [0.1, 0.2, 0.3],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0]
    ])

    embedding_matrix.load_pretrained_embeddings(pretrained_weights)

    similarity = EmbeddingSimilarity()

    return embedding_matrix, similarity


def test_embedding_to_cosine_similarity(embedding_similarity_pipeline):
    embedding_matrix, similarity = embedding_similarity_pipeline

    token_ids = torch.tensor([1, 2])

    embeddings = embedding_matrix(token_ids)

    result = similarity.cosine_similarity(
        embeddings[0],
        embeddings[1]
    )

    assert torch.allclose(result, torch.tensor(0.0), atol=1e-6)


def test_embedding_to_dot_product(embedding_similarity_pipeline):
    embedding_matrix, similarity = embedding_similarity_pipeline

    token_ids = torch.tensor([1, 2])

    embeddings = embedding_matrix(token_ids)

    result = similarity.dot_product(
        embeddings[0],
        embeddings[1]
    )

    assert torch.allclose(result, torch.tensor(0.0))


def test_embedding_to_euclidean_distance(embedding_similarity_pipeline):
    embedding_matrix, similarity = embedding_similarity_pipeline

    token_ids = torch.tensor([1, 2])

    embeddings = embedding_matrix(token_ids)

    result = similarity.euclidean_distance(
        embeddings[0],
        embeddings[1]
    )

    assert torch.allclose(result, torch.tensor(2 ** 0.5))


def test_similar_embeddings_have_high_cosine_similarity(
    embedding_similarity_pipeline
):
    embedding_matrix, similarity = embedding_similarity_pipeline

    token_ids = torch.tensor([1, 1])

    embeddings = embedding_matrix(token_ids)

    result = similarity.cosine_similarity(
        embeddings[0],
        embeddings[1]
    )

    assert torch.allclose(result, torch.tensor(1.0))


def test_opposite_embeddings_have_negative_cosine_similarity(
    embedding_similarity_pipeline
):
    embedding_matrix, similarity = embedding_similarity_pipeline

    token_ids = torch.tensor([1, 3])

    embeddings = embedding_matrix(token_ids)

    result = similarity.cosine_similarity(
        embeddings[0],
        embeddings[1]
    )

    assert torch.allclose(result, torch.tensor(-1.0))
