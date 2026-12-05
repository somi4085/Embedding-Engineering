import torch
import sys
import cProfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.similarity import EmbeddingSimilarity


DEVICE = torch.device("cpu")
EMBEDDING_DIM = 768
BATCH_SIZE = 1024

def create_embeddings():
    embedding_a = torch.randn(BATCH_SIZE,EMBEDDING_DIM, device=DEVICE)
    embedding_b = torch.randn(BATCH_SIZE,EMBEDDING_DIM,device=DEVICE)
    return embedding_a, embedding_b

def run_similarity_operation(embedding_a,embedding_b):
    # embedding_a, embedding_b = create_embeddings()
    similarity = EmbeddingSimilarity()
    #similarity
    similarity.cosine_similarity(embedding_a,embedding_b)

    # dor product
    similarity.dot_product(embedding_a, embedding_b)
    #euclidean
    similarity.euclidean_distance(embedding_a,embedding_b)

if __name__ == "__main__":
    embedding_a, embedding_b = create_embeddings()
    profiler = cProfile.Profile()

    profiler.enable()
    for _ in range(100):
        run_similarity_operation(embedding_a, embedding_b)
    profiler.disable()
    profiler.print_stats(sort="cumulative")
