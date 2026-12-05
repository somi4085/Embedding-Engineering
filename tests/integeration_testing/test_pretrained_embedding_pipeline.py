
import pytest
import torch

from src.embeddings.pretrained_embeddings import PretrainedEmbeddingLoader
from src.embeddings.embedding_matrix import EmbeddingMatrix


@pytest.fixture
def pretrained_pipeline(tmp_path):
    glove_file = tmp_path / "embeddings.txt"

    glove_file.write_text(
        "hello 1.0 2.0 3.0\n"
        "world 4.0 5.0 6.0\n"
        "python 7.0 8.0 9.0\n",
        encoding="utf-8"
    )

    loader = PretrainedEmbeddingLoader()
    pretrained_weights = loader.load_glove_embeddings(glove_file)

    embedding_matrix = EmbeddingMatrix(
        vocab_size=loader.vocab_size,
        embedding_dim=loader.embedding_dim
    )

    embedding_matrix.load_pretrained_embeddings(pretrained_weights)

    return loader, embedding_matrix


def test_pretrained_weights_loaded_into_embedding_matrix(pretrained_pipeline):
    loader, embedding_matrix = pretrained_pipeline

    assert torch.allclose(
        embedding_matrix.get_embedding_weights(),
        loader.embedding_weights
    )


def test_pretrained_word_embedding_matches_matrix(pretrained_pipeline):
    loader, embedding_matrix = pretrained_pipeline

    word = "hello"
    word_id = loader.get_word_id(word)

    pretrained_embedding = loader.get_word_embedding(word)
    matrix_embedding = embedding_matrix.get_token_embedding(word_id)

    assert torch.allclose(pretrained_embedding, matrix_embedding)


def test_pretrained_batch_embeddings_match_matrix(pretrained_pipeline):
    loader, embedding_matrix = pretrained_pipeline

    words = ["hello", "python"]

    word_ids = [
        loader.get_word_id(word)
        for word in words
    ]

    pretrained_embeddings = loader.get_word_embeddings(words)
    matrix_embeddings = embedding_matrix.get_token_embeddings(word_ids)

    assert torch.allclose(pretrained_embeddings, matrix_embeddings)


def test_pretrained_vocabulary_and_matrix_dimensions(pretrained_pipeline):
    loader, embedding_matrix = pretrained_pipeline

    assert embedding_matrix.get_vocabulary_size() == loader.vocab_size
    assert embedding_matrix.get_embedding_dimension() == loader.embedding_dim

    assert embedding_matrix.get_embedding_matrix_shape() == (
        loader.vocab_size,
        loader.embedding_dim
    )
