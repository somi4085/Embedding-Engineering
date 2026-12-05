
import pytest
import torch

from src.embeddings.embedding_pooling import EmbeddingPooling


@pytest.fixture
def pooling():
    return EmbeddingPooling()


def test_mean_pooling(pooling):
    embeddings = torch.tensor([
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ],
        [
            [2.0, 4.0, 6.0],
            [4.0, 6.0, 8.0],
            [6.0, 8.0, 10.0]
        ]
    ])

    result = pooling.mean_pooling(embeddings)

    expected = torch.tensor([
        [4.0, 5.0, 6.0],
        [4.0, 6.0, 8.0]
    ])

    assert torch.equal(result, expected)
    assert result.shape == (2, 3)


def test_max_pooling(pooling):
    embeddings = torch.tensor([
        [
            [1.0, 8.0, 3.0],
            [4.0, 5.0, 9.0],
            [7.0, 2.0, 6.0]
        ],
        [
            [2.0, 4.0, 6.0],
            [8.0, 3.0, 10.0],
            [6.0, 9.0, 5.0]
        ]
    ])

    result = pooling.max_pooling(embeddings)

    expected = torch.tensor([
        [7.0, 8.0, 9.0],
        [8.0, 9.0, 10.0]
    ])

    assert torch.equal(result, expected)
    assert result.shape == (2, 3)


def test_cls_pooling(pooling):
    embeddings = torch.tensor([
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ],
        [
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
            [16.0, 17.0, 18.0]
        ]
    ])

    result = pooling.cls_pooling(embeddings)

    expected = torch.tensor([
        [1.0, 2.0, 3.0],
        [10.0, 11.0, 12.0]
    ])

    assert torch.equal(result, expected)
    assert result.shape == (2, 3)


def test_mean_pooling_single_token(pooling):
    embeddings = torch.tensor([
        [[1.0, 2.0, 3.0]]
    ])

    result = pooling.mean_pooling(embeddings)

    assert torch.equal(result, torch.tensor([[1.0, 2.0, 3.0]]))


def test_max_pooling_single_token(pooling):
    embeddings = torch.tensor([
        [[1.0, 2.0, 3.0]]
    ])

    result = pooling.max_pooling(embeddings)

    assert torch.equal(result, torch.tensor([[1.0, 2.0, 3.0]]))


def test_cls_pooling_single_token(pooling):
    embeddings = torch.tensor([
        [[1.0, 2.0, 3.0]]
    ])

    result = pooling.cls_pooling(embeddings)

    assert torch.equal(result, torch.tensor([[1.0, 2.0, 3.0]]))


def test_mean_pooling_invalid_dimensions(pooling):
    embeddings = torch.randn(2, 3)

    with pytest.raises(ValueError):
        pooling.mean_pooling(embeddings)


def test_max_pooling_invalid_dimensions(pooling):
    embeddings = torch.randn(2, 3)

    with pytest.raises(ValueError):
        pooling.max_pooling(embeddings)


def test_cls_pooling_invalid_dimensions(pooling):
    embeddings = torch.randn(2, 3)

    with pytest.raises(ValueError):
        pooling.cls_pooling(embeddings)


def test_cls_pooling_empty_sequence(pooling):
    embeddings = torch.empty(2, 0, 64)

    with pytest.raises(ValueError):
        pooling.cls_pooling(embeddings)


def test_mean_pooling_empty_sequence(pooling):
    embeddings = torch.empty(2, 0, 64)

    result = pooling.mean_pooling(embeddings)

    assert result.shape == (2, 64)
    assert torch.isnan(result).all()


def test_max_pooling_empty_sequence(pooling):
    embeddings = torch.empty(2, 0, 64)

    with pytest.raises(IndexError):
        pooling.max_pooling(embeddings)
