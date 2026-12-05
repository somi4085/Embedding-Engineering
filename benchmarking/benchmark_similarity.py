import sys
import time
import torch
import psutil
import statistics
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

from src.embeddings.similarity import EmbeddingSimilarity

#configurations
EMBEDDING_DIM = 768
BATCH_SIZES = [1,8,16,32,64,128,512,1024]
WARMUP_RUNS = 10
BENCHMARK_RUNS = 1000
DEVICE = torch.device("cpu")

similarity = EmbeddingSimilarity()
process = psutil.Process()
def create_embeddings(batch_size,embedding_dim):
    embedding_a = torch.randn(batch_size,embedding_dim,device=DEVICE)
    embedding_b = torch.randn(batch_size,embedding_dim,device=DEVICE)

    return embedding_a, embedding_b



def measure_latency(operation):
    """
    Measure similarity operation latency over multiple runs.
    """

    REPEATS_PER_RUN = 100

    # Warmup
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            for _ in range(REPEATS_PER_RUN):
                operation()

    latencies = []

    # Actual benchmark
    with torch.inference_mode():
        for _ in range(BENCHMARK_RUNS):

            start_time = time.perf_counter()

            for _ in range(REPEATS_PER_RUN):
                operation()

            end_time = time.perf_counter()

            total_latency = (end_time - start_time) * 1000
            latency_per_operation = total_latency / REPEATS_PER_RUN

            latencies.append(latency_per_operation)

    return {
        "mean": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "min": min(latencies),
        "max": max(latencies),
        "std_dev": statistics.stdev(latencies),
        "p95": np.percentile(latencies, 95),
        "p99": np.percentile(latencies, 99),
    }

    


def measure_throughput(batch_size, mean_latency):
    """
    Calculate embedding pairs processed per second.
    """

    latency_seconds = mean_latency / 1000

    if latency_seconds <= 0:
        return 0

    return batch_size / latency_seconds



def measure_memory(operation):
    """
    Measure process RSS memory before and after execution.
    """

    memory_before = process.memory_info().rss / (1024 ** 2)

    with torch.inference_mode():
        operation()

    memory_after = process.memory_info().rss / (1024 ** 2)

    return {
        "before": memory_before,
        "after": memory_after,
        "delta": memory_after - memory_before,
    }



def benchmark_operation(operation_name, operation, batch_size):
    """
    Run latency, throughput and memory benchmarks.
    """

    latency = measure_latency(operation)

    throughput = measure_throughput(
        batch_size,
        latency["mean"]
    )

    memory = measure_memory(operation)

    print(f"\nBenchmark: {operation_name}")
    print(f"Batch size: {batch_size}")

    print(f"Mean latency: {latency['mean']:.4f} ms")
    print(f"Median latency: {latency['median']:.4f} ms")
    print(f"Min latency: {latency['min']:.4f} ms")
    print(f"Max latency: {latency['max']:.4f} ms")
    print(f"Std deviation: {latency['std_dev']:.4f} ms")

    print(f"P95 latency: {latency['p95']:.4f} ms")
    print(f"P99 latency: {latency['p99']:.4f} ms")

    print(f"Throughput: {throughput:.2f} embedding pairs/sec")

    print(f"Memory before: {memory['before']:.2f} MB")
    print(f"Memory after: {memory['after']:.2f} MB")
    print(f"Memory delta: {memory['delta']:.4f} MB")




def run_benchmarks():

    print("\n" + "=" * 50)
    print("EMBEDDING SIMILARITY BENCHMARK")
    print("=" * 50)

    print(f"Device: {DEVICE}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")

    for batch_size in BATCH_SIZES:

        embedding_a, embedding_b = create_embeddings(
            batch_size,
            EMBEDDING_DIM
        )

        # Cosine Similarity
        benchmark_operation(
            "cosine_similarity",
            lambda: similarity.cosine_similarity(
                embedding_a,
                embedding_b
            ),
            batch_size
        )

        # Dot Product
        benchmark_operation(
            "dot_product",
            lambda: similarity.dot_product(
                embedding_a,
                embedding_b
            ),
            batch_size
        )

        # Euclidean Distance
        benchmark_operation(
            "euclidean_distance",
            lambda: similarity.euclidean_distance(
                embedding_a,
                embedding_b
            ),
            batch_size
        )

    print("\n" + "=" * 50)
    print("BENCHMARK COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    run_benchmarks()
