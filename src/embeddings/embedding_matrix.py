
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingMatrix(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        padding_idx: int = None
    ):
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        if padding_idx is not None and not 0 <= padding_idx < vocab_size:
            raise ValueError("padding_idx must be within vocabulary range")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
            padding_idx=self.padding_idx
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)

    def get_embedding_weights(self) -> torch.Tensor:
        return self.embedding.weight

    def get_token_embedding(self, token_id: int) -> torch.Tensor:
        token_id = torch.as_tensor(
            token_id,
            dtype=torch.long,
            device=self.embedding.weight.device
        )
        return self.embedding(token_id)

    def get_token_embeddings(self, token_ids) -> torch.Tensor:
        token_ids = torch.as_tensor(
            token_ids,
            dtype=torch.long,
            device=self.embedding.weight.device
        )
        return self.embedding(token_ids)

    def get_padding_embedding(self) -> torch.Tensor:
        if self.padding_idx is None:
            raise ValueError("Padding index is not configured")

        padding_token = torch.tensor(
            self.padding_idx,
            dtype=torch.long,
            device=self.embedding.weight.device
        )

        return self.embedding(padding_token)

    def get_batch_embeddings(self, batch_token_id) -> torch.Tensor:
        batch_token_id = torch.as_tensor(
            batch_token_id,
            dtype=torch.long,
            device=self.embedding.weight.device
        )
        return self.embedding(batch_token_id)

    def normalize_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return F.normalize(embeddings, p=2, dim=-1)

    def get_embedding_dimension(self) -> int:
        return self.embedding_dim

    def get_vocabulary_size(self) -> int:
        return self.vocab_size

    def get_embedding_matrix_shape(self) -> torch.Size:
        return self.embedding.weight.shape

    def update_token_embedding(
        self,
        token_id: int,
        new_embedding: torch.Tensor
    ) -> None:

        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError("token_id must be an integer")

        if token_id < 0 or token_id >= self.vocab_size:
            raise IndexError("Token ID is out of vocabulary")

        if not isinstance(new_embedding, torch.Tensor):
            raise TypeError("new_embedding must be a torch.Tensor")

        if new_embedding.shape != (self.embedding_dim,):
            raise ValueError("Embedding dimension mismatch")

        with torch.no_grad():
            self.embedding.weight[token_id].copy_(
                new_embedding.to(
                    device=self.embedding.weight.device,
                    dtype=self.embedding.weight.dtype
                )
            )

    def reset_embeddings(self) -> None:
        self.embedding.reset_parameters()

    def initialize_normal(
        self,
        mean: float = 0.0,
        std: float = 1.0
    ) -> None:

        if std < 0:
            raise ValueError("std must be non-negative")

        with torch.no_grad():
            nn.init.normal_(
                self.embedding.weight,
                mean=mean,
                std=std
            )

            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].zero_()

    def initialize_uniform(
        self,
        lower_bound: float = -0.1,
        upper_bound: float = 0.1
    ) -> None:

        if lower_bound >= upper_bound:
            raise ValueError("lower_bound must be less than upper_bound")

        with torch.no_grad():
            nn.init.uniform_(
                self.embedding.weight,
                a=lower_bound,
                b=upper_bound
            )

            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].zero_()

    def initialize_xavier(self) -> None:
        with torch.no_grad():
            nn.init.xavier_uniform_(self.embedding.weight)

            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].zero_()

    def freeze_embeddings(self) -> None:
        self.embedding.weight.requires_grad = False

    def unfreeze_embeddings(self) -> None:
        self.embedding.weight.requires_grad = True

    def load_pretrained_embeddings(
        self,
        pretrained_weights: torch.Tensor
    ) -> None:

        if not isinstance(pretrained_weights, torch.Tensor):
            raise TypeError("pretrained_weights must be a torch.Tensor")

        if pretrained_weights.shape != self.embedding.weight.shape:
            raise ValueError("Pretrained embedding shape mismatch")

        with torch.no_grad():
            self.embedding.weight.copy_(
                pretrained_weights.to(
                    device=self.embedding.weight.device,
                    dtype=self.embedding.weight.dtype
                )
            )

            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].zero_()

    def save_embeddings(self, file_path: str) -> None:
        torch.save(
            self.embedding.weight.detach().cpu(),
            file_path
        )

    def load_embeddings(self, file_path: str) -> None:
        loaded_weights = torch.load(
            file_path,
            map_location="cpu",
            weights_only=True
        )

        if not isinstance(loaded_weights, torch.Tensor):
            raise TypeError("Saved embeddings must contain a tensor")

        if loaded_weights.shape != self.embedding.weight.shape:
            raise ValueError("Saved embeddings shape mismatch")

        with torch.no_grad():
            self.embedding.weight.copy_(
                loaded_weights.to(
                    device=self.embedding.weight.device,
                    dtype=self.embedding.weight.dtype
                )
            )

            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].zero_()

    def move_to_device(self, device: torch.device) -> None:
        self.to(device)

    def get_embedding_device(self) -> torch.device:
        return self.embedding.weight.device

    def get_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.embedding.parameters()
            if parameter.requires_grad
        )
