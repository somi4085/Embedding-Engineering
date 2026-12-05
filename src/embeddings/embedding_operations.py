
import torch


class EmbeddingOperations:

    def add_embeddings(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor
    ) -> torch.Tensor:
        result = embedding_a + embedding_b
        return result

    def subtract_embeddings(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor
    ) -> torch.Tensor:
        result = embedding_a - embedding_b
        return result

    def scale_embedding(
        self,
        embedding_a: torch.Tensor,
        scalar: float
    ) -> torch.Tensor:
        result = embedding_a * scalar
        return result

    def average_embeddings(
        self,
        embeddings: torch.Tensor
    ) -> torch.Tensor:
        result = torch.mean(embeddings, dim=0)
        return result
