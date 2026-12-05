
import pytest
import torch

from src.embeddings.pretrained_embeddings import PretrainedEmbeddingLoader
from src.embeddings.embedding_matrix import EmbeddingMatrix
from src.embeddings.embedding_pooling import EmbeddingPooling
from src.embeddings.embedding_operations import EmbeddingOperations
from src.embeddings.similarity import EmbeddingSimilarity


@pytest.fixture
def complete_pipeline(tmp_path):
    glove_file = tmp_path / "embeddings.txt"

    glove_file.write_text(
        "hello 1.0 0.0 0.0\n"
        "world 0.0 1.0 0.0\n"
        "python 0.0 0.0 1.0\n"
        "engineering 1.0 1.0 0.0\n",
        encoding="utf-8"
    )

    loader = PretrainedEmbeddingLoader()
    weights = loader.load_glove_embeddings(glove_file)

    embedding_matrix = EmbeddingMatrix(
        vocab_size=loader.vocab_size,
        embedding_dim=loader.embedding_dim
    )

    embedding_matrix.load_pretrained_embeddings(weights)

    pooling = EmbeddingPooling()
    operations = EmbeddingOperations()
    similarity = EmbeddingSimilarity()

    return loader, embedding_matrix, pooling, operations, similarity


def test_complete_embedding_workflow(complete_pipeline):
    loader, matrix, pooling, operations, similarity = complete_pipeline

    words = ["hello", "world", "engineering"]

    token_ids = torch.tensor([
        [loader.get_word_id(word) for word in words]
    ])

    embeddings = matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    scaled = operations.scale_embedding(pooled, 2.0)

    result = similarity.cosine_similarity(pooled, scaled)

    assert embeddings.shape == (1, 3, 3)
    assert pooled.shape == (1, 3)
    assert scaled.shape == (1, 3)
    assert torch.allclose(result, torch.tensor([1.0]))


def test_complete_pipeline_produces_finite_values(complete_pipeline):
    loader, matrix, pooling, operations, similarity = complete_pipeline

    words = ["hello", "python"]

    token_ids = torch.tensor([
        [loader.get_word_id(word) for word in words]
    ])

    embeddings = matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)
    normalized = matrix.normalize_embeddings(pooled)

    assert torch.isfinite(embeddings).all()
    assert torch.isfinite(pooled).all()
    assert torch.isfinite(normalized).all()


def test_complete_pipeline_preserves_embedding_dimension(complete_pipeline):
    loader, matrix, pooling, operations, similarity = complete_pipeline

    words = ["hello", "world", "python"]

    token_ids = torch.tensor([
        [loader.get_word_id(word) for word in words]
    ])

    embeddings = matrix(token_ids)
    pooled = pooling.mean_pooling(embeddings)

    assert pooled.shape[-1] == loader.embedding_dim


def test_complete_pipeline_similarity_between_sentences(complete_pipeline):
    loader, matrix, pooling, operations, similarity = complete_pipeline

    sentence_a = ["hello", "engineering"]
    sentence_b = ["world", "python"]

    ids_a = torch.tensor([
        [loader.get_word_id(word) for word in sentence_a]
    ])

    ids_b = torch.tensor([
        [loader.get_word_id(word) for word in sentence_b]
    ])

    embedding_a = pooling.mean_pooling(matrix(ids_a))
    embedding_b = pooling.mean_pooling(matrix(ids_b))

    result = similarity.cosine_similarity(embedding_a, embedding_b)

    assert result.shape == (1,)
    assert torch.isfinite(result).all()
