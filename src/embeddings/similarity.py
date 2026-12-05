
import torch
import torch.nn.functional as F


class EmbeddingSimilarity:

    def cosine_similarity(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor
    ) -> torch.Tensor:

        similarity = F.cosine_similarity(
            embedding_a,
            embedding_b,
            dim=-1
        )

        return similarity

    def dot_product(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor
    ) -> torch.Tensor:

        similarity = torch.sum(
            embedding_a * embedding_b,
            dim=-1
        )

        return similarity

    def euclidean_distance(
        self,
        embedding_a: torch.Tensor,
        embedding_b: torch.Tensor
    ) -> torch.Tensor:

        distance = torch.norm(
            embedding_a - embedding_b,
            p=2,
            dim=-1
        )

        return distance

    def cosine_similarity_normalized(self, embedding_a, embedding_b):
        if embedding_a.shape != embedding_b.shape:
            raise ValueError("Both embeddings must have the same shape")

        similarity = torch.sum(embedding_a*embedding_b, dim=-1)

        return similarity
                             
