
import torch
import math


class PretrainedEmbeddingLoader:

    def __init__(self):
        self.vocabulary: dict[str, int] = {}
        self.embedding_weights: torch.Tensor | None = None
        self.embedding_dim: int | None = None
        self.vocab_size: int = 0

    def load_glove_embeddings(self, file_path: str) -> torch.Tensor:

        new_vocabulary = {}
        embeddings = []

        with open(file_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                values = line.strip().split()

                if not values:
                    continue

                word = values[0]

                if word in new_vocabulary:
                    raise ValueError(
                        f"Duplicate word found at line {line_number}: {word}"
                    )

                try:
                    vector = [float(value) for value in values[1:]]

                except ValueError as error:
                    raise ValueError(
                        f"Invalid embedding value at line {line_number} "
                        f"for word: {word}"
                    ) from error

                new_vocabulary[word] = len(new_vocabulary)
                embeddings.append(vector)

        self.validate_embeddings(embeddings)

        new_embedding_weights = torch.tensor(
            embeddings,
            dtype=torch.float32
        )

        self.vocabulary = new_vocabulary
        self.embedding_weights = new_embedding_weights
        self.embedding_dim = new_embedding_weights.shape[1]
        self.vocab_size = len(new_vocabulary)

        self.validate_loader_state()

        return self.embedding_weights

    def validate_embeddings(self, embeddings: list) -> bool:

        if not embeddings:
            raise ValueError("Embeddings cannot be empty")

        expected_dimension = len(embeddings[0])

        if expected_dimension == 0:
            raise ValueError("Embedding vector cannot be empty")

        for vector in embeddings:

            if len(vector) != expected_dimension:
                raise ValueError("Inconsistent embedding dimensions")

            for value in vector:

                if not isinstance(value, (int, float)):
                    raise ValueError("Embedding values must be numeric")

                if not math.isfinite(value):
                    raise ValueError("Embedding values must be finite")

        return True

    def validate_loader_state(self) -> bool:

        if not self.vocabulary:
            raise ValueError("Vocabulary cannot be empty")

        if self.embedding_weights is None:
            raise ValueError("Embedding weights are not loaded")

        if self.embedding_weights.ndim != 2:
            raise ValueError("Embedding weights must be a 2D matrix")

        if len(self.vocabulary) != self.embedding_weights.shape[0]:
            raise ValueError("Vocabulary and embedding matrix size mismatch")

        if self.embedding_dim != self.embedding_weights.shape[1]:
            raise ValueError("Embedding dimension mismatch")

        if self.vocab_size != len(self.vocabulary):
            raise ValueError("Stored vocabulary size mismatch")

        expected_ids = set(range(len(self.vocabulary)))

        if set(self.vocabulary.values()) != expected_ids:
            raise ValueError("Vocabulary IDs are inconsistent")

        return True

    def get_word_embedding(self, word: str) -> torch.Tensor:

        if self.embedding_weights is None:
            raise RuntimeError("Embeddings are not loaded")

        if word not in self.vocabulary:
            raise KeyError(f"Word not found in vocabulary: {word}")

        word_id = self.vocabulary[word]

        return self.embedding_weights[word_id]

    def get_word_id(self, word: str) -> int:

        if self.embedding_weights is None:
            raise RuntimeError("Embeddings are not loaded")

        if word not in self.vocabulary:
            raise KeyError(f"Word not found in vocabulary: {word}")

        return self.vocabulary[word]

    def get_word_from_id(self, word_id: int) -> str:

        if self.embedding_weights is None:
            raise RuntimeError("Embeddings are not loaded")

        if not isinstance(word_id, int) or isinstance(word_id, bool):
            raise TypeError("Word ID must be an integer")

        for word, token_id in self.vocabulary.items():

            if token_id == word_id:
                return word

        raise KeyError(f"Word ID not found: {word_id}")

    def get_word_embeddings(self, words: list | tuple) -> torch.Tensor:

        if self.embedding_weights is None:
            raise RuntimeError("Embeddings are not loaded")

        if not isinstance(words, (list, tuple)):
            raise TypeError("Words must be a list or tuple")

        if not words:
            raise ValueError("Words list cannot be empty")

        word_ids = []

        for word in words:

            if not isinstance(word, str):
                raise TypeError("Each word must be a string")

            if word not in self.vocabulary:
                raise KeyError(f"Word not found in vocabulary: {word}")

            word_ids.append(self.vocabulary[word])

        word_ids = torch.tensor(word_ids, dtype=torch.long)

        return self.embedding_weights[word_ids]
