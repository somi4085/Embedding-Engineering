
import pytest
import torch

from src.embeddings.pretrained_embeddings import PretrainedEmbeddingLoader


@pytest.fixture
def loader():
    return PretrainedEmbeddingLoader()


@pytest.fixture
def glove_file(tmp_path):
    file_path = tmp_path / "glove.txt"

    content = (
        "hello 0.1 0.2 0.3\n"
        "world 0.4 0.5 0.6\n"
        "python 0.7 0.8 0.9\n"
    )

    file_path.write_text(content, encoding="utf-8")

    return file_path


@pytest.fixture
def loaded_loader(loader, glove_file):
    loader.load_glove_embeddings(str(glove_file))
    return loader


def test_loader_initialization(loader):
    assert loader.vocabulary == {}
    assert loader.embedding_weights is None
    assert loader.embedding_dim is None
    assert loader.vocab_size == 0


def test_load_glove_embeddings(loader, glove_file):
    weights = loader.load_glove_embeddings(str(glove_file))

    assert weights.shape == (3, 3)
    assert weights.dtype == torch.float32
    assert loader.vocab_size == 3
    assert loader.embedding_dim == 3


def test_vocabulary_mapping(loaded_loader):
    assert loaded_loader.vocabulary == {
        "hello": 0,
        "world": 1,
        "python": 2
    }


def test_load_glove_embeddings_empty_file(loader, tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        loader.load_glove_embeddings(str(file_path))


def test_load_glove_embeddings_duplicate_words(loader, tmp_path):
    file_path = tmp_path / "duplicate.txt"

    file_path.write_text(
        "hello 0.1 0.2\n"
        "hello 0.3 0.4\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Duplicate word"):
        loader.load_glove_embeddings(str(file_path))


def test_load_glove_embeddings_invalid_values(loader, tmp_path):
    file_path = tmp_path / "invalid.txt"

    file_path.write_text(
        "hello 0.1 abc 0.3\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Invalid embedding value"):
        loader.load_glove_embeddings(str(file_path))


def test_load_glove_embeddings_inconsistent_dimensions(loader, tmp_path):
    file_path = tmp_path / "inconsistent.txt"

    file_path.write_text(
        "hello 0.1 0.2 0.3\n"
        "world 0.4 0.5\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
        loader.load_glove_embeddings(str(file_path))


def test_load_glove_embeddings_non_finite_values(loader, tmp_path):
    file_path = tmp_path / "non_finite.txt"

    file_path.write_text(
        "hello 0.1 nan 0.3\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="finite"):
        loader.load_glove_embeddings(str(file_path))


def test_load_glove_embeddings_missing_file(loader, tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        loader.load_glove_embeddings(str(file_path))


def test_validate_embeddings_valid_data(loader):
    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    assert loader.validate_embeddings(embeddings) is True


def test_validate_embeddings_empty_data(loader):
    with pytest.raises(ValueError):
        loader.validate_embeddings([])


def test_validate_embeddings_empty_vector(loader):
    with pytest.raises(ValueError):
        loader.validate_embeddings([[]])


def test_validate_embeddings_inconsistent_dimensions(loader):
    embeddings = [
        [0.1, 0.2],
        [0.3, 0.4, 0.5]
    ]

    with pytest.raises(ValueError):
        loader.validate_embeddings(embeddings)


def test_validate_loader_state(loaded_loader):
    assert loaded_loader.validate_loader_state() is True


def test_validate_loader_state_without_loading(loader):
    with pytest.raises(ValueError):
        loader.validate_loader_state()


def test_get_word_embedding(loaded_loader):
    embedding = loaded_loader.get_word_embedding("hello")

    expected = torch.tensor([0.1, 0.2, 0.3])

    assert torch.allclose(embedding, expected)


def test_get_word_embedding_unknown_word(loaded_loader):
    with pytest.raises(KeyError):
        loaded_loader.get_word_embedding("unknown")


def test_get_word_embedding_before_loading(loader):
    with pytest.raises(RuntimeError):
        loader.get_word_embedding("hello")


def test_get_word_id(loaded_loader):
    assert loaded_loader.get_word_id("hello") == 0
    assert loaded_loader.get_word_id("world") == 1


def test_get_word_id_unknown_word(loaded_loader):
    with pytest.raises(KeyError):
        loaded_loader.get_word_id("unknown")


def test_get_word_from_id(loaded_loader):
    assert loaded_loader.get_word_from_id(0) == "hello"
    assert loaded_loader.get_word_from_id(1) == "world"


def test_get_word_from_id_invalid_type(loaded_loader):
    with pytest.raises(TypeError):
        loaded_loader.get_word_from_id("0")


def test_get_word_from_id_boolean(loaded_loader):
    with pytest.raises(TypeError):
        loaded_loader.get_word_from_id(True)


def test_get_word_from_id_unknown_id(loaded_loader):
    with pytest.raises(KeyError):
        loaded_loader.get_word_from_id(100)


def test_get_word_embeddings(loaded_loader):
    embeddings = loaded_loader.get_word_embeddings(
        ["hello", "world"]
    )

    assert embeddings.shape == (2, 3)

    expected = torch.tensor([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ])

    assert torch.allclose(embeddings, expected)


def test_get_word_embeddings_single_word(loaded_loader):
    embeddings = loaded_loader.get_word_embeddings(["hello"])

    assert embeddings.shape == (1, 3)


def test_get_word_embeddings_empty_list(loaded_loader):
    with pytest.raises(ValueError):
        loaded_loader.get_word_embeddings([])


def test_get_word_embeddings_invalid_input(loaded_loader):
    with pytest.raises(TypeError):
        loaded_loader.get_word_embeddings("hello")


def test_get_word_embeddings_unknown_word(loaded_loader):
    with pytest.raises(KeyError):
        loaded_loader.get_word_embeddings(["hello", "unknown"])


def test_get_word_embeddings_invalid_word_type(loaded_loader):
    with pytest.raises(TypeError):
        loaded_loader.get_word_embeddings(["hello", 123])


def test_get_word_embeddings_before_loading(loader):
    with pytest.raises(RuntimeError):
        loader.get_word_embeddings(["hello"])
