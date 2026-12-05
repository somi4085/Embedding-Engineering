
import sys
import time
import statistics
from pathlib import Path

import numpy as np
import torch
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings.embedding_operations import EmbeddingOperations


# Configuration
EMBEDDING_DIM = 768

BATCH_SIZES = [1, 8, 32, 64, 128, 512, 1024]

WARMUP_RUNS = 10
BENCHMARK_RUNS = 1000

DEVICE = torch.device("cpu")


operations = EmbeddingOperations()
process = psutil.Process()


def measure_latency(operation):
    """
    Measure execution latency over multiple runs.
    """

    # Warmup
    for _ in range(WARMUP_RUNS):
        operation()

    latencies = []

    for _ in range(BENCHMARK_RUNS):
        start_time = time.perf_counter()

        operation()

        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000

        latencies.append(latency)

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
    Calculate input vectors processed per second.
    """

    latency_seconds = mean_latency / 1000

    if latency_seconds <= 0:
        return 0

    return batch_size / latency_seconds


def measure_memory(operation):
    """
    Measure process RSS before and after execution.
    """

    memory_before = process.memory_info().rss / (1024 ** 2)

    operation()

    memory_after = process.memory_info().rss / (1024 ** 2)

    return {
        "before": memory_before,
        "after": memory_after,
        "delta": memory_after - memory_before,
    }


def create_embeddings(batch_size):
    """
    Create sample embedding tensors.
    """

    embedding_a = torch.randn(
        batch_size,
        EMBEDDING_DIM,
        device=DEVICE
    )

    embedding_b = torch.randn(
        batch_size,
        EMBEDDING_DIM,
        device=DEVICE
    )

    embeddings = torch.randn(
        batch_size,
        EMBEDDING_DIM,
        device=DEVICE
    )

    return embedding_a, embedding_b, embeddings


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

    print(f"Throughput: {throughput:.2f} vectors/sec")

    print(f"Memory before: {memory['before']:.2f} MB")
    print(f"Memory after: {memory['after']:.2f} MB")
    print(f"Memory delta: {memory['delta']:.4f} MB")


def run_benchmarks():

    print("\n" + "=" * 50)
    print("EMBEDDING OPERATIONS BENCHMARK")
    print("=" * 50)

    print(f"Device: {DEVICE}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")

    for batch_size in BATCH_SIZES:

        embedding_a, embedding_b, embeddings = create_embeddings(
            batch_size
        )

        # Addition
        benchmark_operation(
            "add_embeddings",
            lambda: operations.add_embeddings(
                embedding_a,
                embedding_b
            ),
            batch_size
        )

        # Subtraction
        benchmark_operation(
            "subtract_embeddings",
            lambda: operations.subtract_embeddings(
                embedding_a,
                embedding_b
            ),
            batch_size
        )

        # Scaling
        benchmark_operation(
            "scale_embedding",
            lambda: operations.scale_embedding(
                embedding_a,
                2.0
            ),
            batch_size
        )

        # Average
        benchmark_operation(
            "average_embeddings",
            lambda: operations.average_embeddings(
                embeddings
            ),
            batch_size
        )

    print("\n" + "=" * 50)
    print("BENCHMARK COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    run_benchmarks()
