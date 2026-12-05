
import sys
import time
import torch
import statistics
import psutil
from pathlib import Path

# Project root setup
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.similarity import EmbeddingSimilarity


# Configuration
BATCH_SIZE = 1024
EMBEDDING_DIM = 768
DEVICE = "cpu"

WARMUP_RUNS = 100
BENCHMARK_RUNS = 1000

similarity = EmbeddingSimilarity()
process = psutil.Process()


def create_embeddings():
    """Create random embedding batches."""

    embedding_a = torch.randn(
        BATCH_SIZE,
        EMBEDDING_DIM,
        device=DEVICE
    )

    embedding_b = torch.randn(
        BATCH_SIZE,
        EMBEDDING_DIM,
        device=DEVICE
    )

    return embedding_a, embedding_b


def measure_latency(operation):
    """Measure average operation latency."""

    latencies = []

    with torch.inference_mode():

        # Warmup
        for _ in range(WARMUP_RUNS):
            operation()

        # Benchmark
        for _ in range(BENCHMARK_RUNS):

            start_time = time.perf_counter()

            operation()

            end_time = time.perf_counter()

            latency = (end_time - start_time) * 1000

            latencies.append(latency)

    return {
        "mean": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "p95": sorted(latencies)[int(BENCHMARK_RUNS * 0.95)],
        "p99": sorted(latencies)[int(BENCHMARK_RUNS * 0.99)]
    }


def main():

    print("\nCreating embeddings...")

    embedding_a, embedding_b = create_embeddings()

    # Normalize once, outside the optimized operation benchmark
    normalized_a = torch.nn.functional.normalize(
        embedding_a,
        p=2,
        dim=-1
    )

    normalized_b = torch.nn.functional.normalize(
        embedding_b,
        p=2,
        dim=-1
    )

    print("\nBenchmarking original cosine similarity...")

    original_results = measure_latency(
        lambda: similarity.cosine_similarity(
            embedding_a,
            embedding_b
        )
    )

    print("\nBenchmarking optimized cosine similarity...")

    optimized_results = measure_latency(
        lambda: similarity.cosine_similarity_normalized(
            normalized_a,
            normalized_b
        )
    )

    print("\nMeasuring normalization cost...")

    normalization_results = measure_latency(
        lambda: (
            torch.nn.functional.normalize(embedding_a, p=2, dim=-1),
            torch.nn.functional.normalize(embedding_b, p=2, dim=-1)
        )
    )

    print("\n========== BENCHMARK RESULTS ==========")

    print("\nOriginal Cosine Similarity")
    for metric, value in original_results.items():
        print(f"{metric}: {value:.6f} ms")

    print("\nOptimized Cosine Similarity")
    for metric, value in optimized_results.items():
        print(f"{metric}: {value:.6f} ms")

    print("\nNormalization Cost (both batches)")
    for metric, value in normalization_results.items():
        print(f"{metric}: {value:.6f} ms")

    original_latency = original_results["mean"]
    optimized_latency = optimized_results["mean"]

    speedup = original_latency / optimized_latency

    print("\n========== COMPARISON ==========")
    print(f"Original latency: {original_latency:.6f} ms")
    print(f"Optimized latency: {optimized_latency:.6f} ms")
    print(f"Speedup: {speedup:.2f}x")

    print("\n========== MEMORY ==========")
    print(f"Process RSS: {process.memory_info().rss / (1024 ** 2):.2f} MB")

    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":
    embedding_a, embedding_b = create_embeddings()

    # Original cosine similarity
    original_output = similarity.cosine_similarity(
        embedding_a,
        embedding_b
    )

    # Normalize the same embeddings
    normalized_a = torch.nn.functional.normalize(
        embedding_a,
        p=2,
        dim=-1
    )

    normalized_b = torch.nn.functional.normalize(
        embedding_b,
        p=2,
        dim=-1
    )

    # Optimized cosine similarity
    optimized_output = similarity.cosine_similarity_normalized(
        normalized_a,
        normalized_b
    )

    # Compare outputs
    max_difference = torch.max(
        torch.abs(original_output - optimized_output)
    ).item()

    print(f"Maximum difference: {max_difference:.10f}")

    assert torch.allclose(
        original_output,
        optimized_output,
        rtol=1e-5,
        atol=1e-6
    ), "Cosine similarity outputs do not match!"

    print("Correctness validation passed!")