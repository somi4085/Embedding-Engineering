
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

from src.embeddings.embedding_pooling import EmbeddingPooling


# Configuration
EMBEDDING_DIM = 768
SEQUENCE_LENGTH = 128

BATCH_SIZES = [1, 8, 32, 64, 128, 512, 1024]

WARMUP_RUNS = 10
BENCHMARK_RUNS = 1000

DEVICE = torch.device("cpu")


# Initialize components
pooling = EmbeddingPooling()
process = psutil.Process()


def create_embeddings(batch_size):
    """
    Create sample embeddings for pooling benchmarks.
    """

    embeddings = torch.randn(
        batch_size,
        SEQUENCE_LENGTH,
        EMBEDDING_DIM,
        device=DEVICE
    )

    return embeddings


def measure_latency(operation):
    """
    Measure pooling operation latency over multiple runs.
    """

    # Warmup
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            operation()

    latencies = []

    # Actual benchmark
    with torch.inference_mode():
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
    Calculate sequences processed per second.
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

    print(f"Throughput: {throughput:.2f} sequences/sec")

    print(f"Memory before: {memory['before']:.2f} MB")
    print(f"Memory after: {memory['after']:.2f} MB")
    print(f"Memory delta: {memory['delta']:.4f} MB")


def run_benchmarks():

    print("\n" + "=" * 50)
    print("EMBEDDING POOLING BENCHMARK")
    print("=" * 50)

    print(f"Device: {DEVICE}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Benchmark runs: {BENCHMARK_RUNS}")

    for batch_size in BATCH_SIZES:

        embeddings = create_embeddings(batch_size)

        # Mean Pooling
        benchmark_operation(
            "mean_pooling",
            lambda: pooling.mean_pooling(embeddings),
            batch_size
        )

        # Max Pooling
        benchmark_operation(
            "max_pooling",
            lambda: pooling.max_pooling(embeddings),
            batch_size
        )

        # CLS Pooling
        benchmark_operation(
            "cls_pooling",
            lambda: pooling.cls_pooling(embeddings),
            batch_size
        )

    print("\n" + "=" * 50)
    print("BENCHMARK COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    run_benchmarks()
