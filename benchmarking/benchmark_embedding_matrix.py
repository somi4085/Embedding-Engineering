import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

print("Project root:", PROJECT_ROOT)
print("Root in sys.path:", str(PROJECT_ROOT) in sys.path)

import time
import statistics
import psutil
import os
import torch

from src.embeddings.embedding_matrix import EmbeddingMatrix


VOCAB_SIZE = 50000
EMBEDDING_DIM = 768
SEQUENCE_LENGTH = 128

BATCH_SIZES = [1, 8, 32, 64, 128]

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100

DEVICE = torch.device("cpu")


def create_embedding_matrix():
    return EmbeddingMatrix(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM
    ).to(DEVICE)


def measure_latency(function):
    for _ in range(WARMUP_RUNS):
        function()

    execution_times = []

    for _ in range(BENCHMARK_RUNS):
        start_time = time.perf_counter()

        function()

        end_time = time.perf_counter()

        execution_times.append(
            (end_time - start_time) * 1000
        )

    return {
        "mean_latency_ms": statistics.mean(execution_times),
        "median_latency_ms": statistics.median(execution_times),
        "min_latency_ms": min(execution_times),
        "max_latency_ms": max(execution_times),
        "std_latency_ms": statistics.stdev(execution_times)
    }


def measure_throughput(function, token_count):
    start_time = time.perf_counter()

    for _ in range(BENCHMARK_RUNS):
        function()

    end_time = time.perf_counter()

    total_time = end_time - start_time

    total_tokens = token_count * BENCHMARK_RUNS

    return total_tokens / total_time


def measure_memory(function):
    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss / (1024 ** 2)

    function()

    memory_after = process.memory_info().rss / (1024 ** 2)

    return {
        "memory_before_mb": memory_before,
        "memory_after_mb": memory_after,
        "memory_delta_mb": memory_after - memory_before
    }


def benchmark_single_token_lookup(embedding_matrix):
    token_id = torch.tensor([100], device=DEVICE)

    function = lambda: embedding_matrix.get_token_embedding(token_id.item())

    latency = measure_latency(function)

    throughput = measure_throughput(function, 1)

    memory = measure_memory(function)

    return {
        "benchmark": "single_token_lookup",
        **latency,
        "throughput_tokens_per_second": throughput,
        **memory
    }


def benchmark_batch_lookup(embedding_matrix, batch_size):
    token_ids = torch.randint(
        0,
        VOCAB_SIZE,
        (batch_size, SEQUENCE_LENGTH),
        device=DEVICE
    )

    function = lambda: embedding_matrix.get_batch_embeddings(token_ids)

    latency = measure_latency(function)

    throughput = measure_throughput(
        function,
        batch_size * SEQUENCE_LENGTH
    )

    memory = measure_memory(function)

    return {
        "benchmark": "batch_lookup",
        "batch_size": batch_size,
        "sequence_length": SEQUENCE_LENGTH,
        **latency,
        "throughput_tokens_per_second": throughput,
        **memory
    }


def main():
    embedding_matrix = create_embedding_matrix()

    print("\nEMBEDDING MATRIX BENCHMARK")
    results = []

    single_result = benchmark_single_token_lookup(embedding_matrix)
    results.append(single_result)

    for batch_size in BATCH_SIZES:
        result = benchmark_batch_lookup(
            embedding_matrix,
            batch_size
        )

        results.append(result)

    for result in results:
        print("\nBenchmark:", result["benchmark"])

        if "batch_size" in result:
            print("Batch size:", result["batch_size"])

        print("Mean latency:", round(result["mean_latency_ms"], 4), "ms")
        print("Median latency:", round(result["median_latency_ms"], 4), "ms")
        print("Min latency:", round(result["min_latency_ms"], 4), "ms")
        print("Max latency:", round(result["max_latency_ms"], 4), "ms")
        print("Std deviation:", round(result["std_latency_ms"], 4), "ms")

        print(
            "Throughput:",
            round(result["throughput_tokens_per_second"], 2),
            "tokens/sec"
        )

        print("Memory before:", round(result["memory_before_mb"], 2), "MB")
        print("Memory after:", round(result["memory_after_mb"], 2), "MB")
        print("Memory delta:", round(result["memory_delta_mb"], 4), "MB")


if __name__ == "__main__":
    main()

