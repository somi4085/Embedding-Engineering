
import pytest
import torch

from src.embeddings.embedding_matrix import EmbeddingMatrix


@pytest.fixture
def model():
    return EmbeddingMatrix(
        vocab_size=100,
        embedding_dim=64,
        padding_idx=0
    )


def test_embedding_matrix_initialization(model):
    assert model.vocab_size == 100
    assert model.embedding_dim == 64
    assert model.padding_idx == 0
    assert model.embedding.weight.shape == (100, 64)
    assert model.embedding.padding_idx == 0


def test_invalid_vocabulary_size():
    with pytest.raises(ValueError):
        EmbeddingMatrix(vocab_size=0, embedding_dim=64)


def test_invalid_embedding_dimension():
    with pytest.raises(ValueError):
        EmbeddingMatrix(vocab_size=100, embedding_dim=0)


def test_invalid_padding_index():
    with pytest.raises(ValueError):
        EmbeddingMatrix(vocab_size=100, embedding_dim=64, padding_idx=100)


def test_forward(model):
    token_ids = torch.tensor([1, 2, 3])
    embeddings = model(token_ids)

    assert embeddings.shape == (3, 64)


def test_get_embedding_weights(model):
    weights = model.get_embedding_weights()

    assert isinstance(weights, torch.Tensor)
    assert weights.shape == (100, 64)


def test_get_token_embedding(model):
    embedding = model.get_token_embedding(5)

    assert embedding.shape == (64,)
    assert isinstance(embedding, torch.Tensor)


def test_get_token_embeddings(model):
    embeddings = model.get_token_embeddings([1, 2, 3])

    assert embeddings.shape == (3, 64)


def test_get_padding_embedding(model):
    padding_embedding = model.get_padding_embedding()

    assert padding_embedding.shape == (64,)
    assert torch.equal(
        padding_embedding,
        torch.zeros(64)
    )


def test_get_padding_embedding_without_padding():
    model = EmbeddingMatrix(
        vocab_size=100,
        embedding_dim=64
    )

    with pytest.raises(ValueError):
        model.get_padding_embedding()


def test_get_batch_embeddings(model):
    batch_token_ids = torch.tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    embeddings = model.get_batch_embeddings(batch_token_ids)

    assert embeddings.shape == (2, 3, 64)


def test_normalize_embeddings(model):
    embeddings = torch.randn(2, 3, 64)

    normalized = model.normalize_embeddings(embeddings)

    norms = torch.norm(normalized, p=2, dim=-1)

    assert torch.allclose(
        norms,
        torch.ones_like(norms)
    )


def test_get_embedding_dimension(model):
    assert model.get_embedding_dimension() == 64


def test_get_vocabulary_size(model):
    assert model.get_vocabulary_size() == 100


def test_get_embedding_matrix_shape(model):
    assert model.get_embedding_matrix_shape() == torch.Size([100, 64])


def test_update_token_embedding(model):
    new_embedding = torch.randn(64)

    model.update_token_embedding(5, new_embedding)

    assert torch.equal(
        model.embedding.weight[5],
        new_embedding
    )


def test_update_token_embedding_invalid_id(model):
    new_embedding = torch.randn(64)

    with pytest.raises(IndexError):
        model.update_token_embedding(100, new_embedding)


def test_update_token_embedding_invalid_dimension(model):
    new_embedding = torch.randn(32)

    with pytest.raises(ValueError):
        model.update_token_embedding(5, new_embedding)


def test_reset_embeddings(model):
    model.reset_embeddings()

    assert model.embedding.weight.shape == (100, 64)
    assert torch.equal(
        model.get_padding_embedding(),
        torch.zeros(64)
    )


def test_initialize_normal(model):
    model.initialize_normal(mean=0.0, std=1.0)

    assert model.embedding.weight.shape == (100, 64)
    assert torch.equal(
        model.get_padding_embedding(),
        torch.zeros(64)
    )


def test_initialize_uniform(model):
    model.initialize_uniform(
        lower_bound=-0.1,
        upper_bound=0.1
    )

    weights = model.embedding.weight

    assert torch.all(weights >= -0.1)
    assert torch.all(weights <= 0.1)
    assert torch.equal(
        model.get_padding_embedding(),
        torch.zeros(64)
    )


def test_initialize_uniform_invalid_bounds(model):
    with pytest.raises(ValueError):
        model.initialize_uniform(
            lower_bound=0.5,
            upper_bound=0.1
        )


def test_initialize_xavier(model):
    model.initialize_xavier()

    assert model.embedding.weight.shape == (100, 64)
    assert torch.equal(
        model.get_padding_embedding(),
        torch.zeros(64)
    )


def test_freeze_embeddings(model):
    model.freeze_embeddings()

    assert model.embedding.weight.requires_grad is False


def test_unfreeze_embeddings(model):
    model.freeze_embeddings()
    model.unfreeze_embeddings()

    assert model.embedding.weight.requires_grad is True


def test_load_pretrained_embeddings(model):
    pretrained_weights = torch.randn(100, 64)

    model.load_pretrained_embeddings(pretrained_weights)

    expected_weights = pretrained_weights.clone()
    expected_weights[0].zero_()

    assert torch.equal(
        model.embedding.weight,
        expected_weights
    )


def test_load_pretrained_embeddings_invalid_shape(model):
    pretrained_weights = torch.randn(100, 32)

    with pytest.raises(ValueError):
        model.load_pretrained_embeddings(pretrained_weights)


def test_save_embeddings(model, tmp_path):
    file_path = tmp_path / "embeddings.pt"

    model.save_embeddings(str(file_path))

    assert file_path.exists()


def test_load_embeddings(model, tmp_path):
    file_path = tmp_path / "embeddings.pt"

    expected_weights = torch.randn(100, 64)
    expected_weights[0].zero_()

    torch.save(expected_weights, file_path)

    model.load_embeddings(str(file_path))

    assert torch.equal(
        model.embedding.weight,
        expected_weights
    )


def test_load_embeddings_invalid_shape(model, tmp_path):
    file_path = tmp_path / "invalid_embeddings.pt"

    torch.save(torch.randn(100, 32), file_path)

    with pytest.raises(ValueError):
        model.load_embeddings(str(file_path))


def test_move_to_device(model):
    model.move_to_device(torch.device("cpu"))

    assert model.get_embedding_device() == torch.device("cpu")


def test_get_embedding_device(model):
    assert model.get_embedding_device() == model.embedding.weight.device


def test_get_parameter_count(model):
    expected_count = 100 * 64

    assert model.get_parameter_count() == expected_count
