
import torch


class EmbeddingPooling:

    def mean_pooling(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 3:
            raise ValueError("Expected embeddings with shape (B, S, D)")

        return torch.mean(embeddings, dim=1)

    def max_pooling(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 3:
            raise ValueError("Expected embeddings with shape (B, S, D)")

        return torch.max(embeddings, dim=1).values

    def cls_pooling(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 3:
            raise ValueError("Expected embeddings with shape (B, S, D)")

        if embeddings.shape[1] == 0:
            raise ValueError("Sequence dimension cannot be empty")

        return embeddings[:, 0, :]
