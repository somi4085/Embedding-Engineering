# Embedding Engineering

A hands-on, production-oriented **Embedding Engineering project** built using Python and PyTorch. This project explores the implementation, testing, benchmarking, profiling, and optimization of embedding systems used in machine learning and NLP applications.

## Overview

Embeddings represent tokens, words, or other data as numerical vectors in a continuous vector space.

This project implements the core components of an embedding system, including embedding matrix management, initialization strategies, vector operations, similarity calculations, pooling, and pretrained embedding loading.

The objective is to understand how embedding systems work internally and evaluate their performance through systematic testing and profiling.

## Tech Stack

- Python 3.10
- PyTorch
- NumPy
- Pytest
- pytest-benchmark
- psutil

## Project Architecture

```text
Embedding_Engineering/
│
├── benchmarking/
│   ├── benchmark_embedding_matrix.py
│   ├── benchmark_embedding_operations.py
│   ├── benchmark_embedding_pooling.py
│   ├── benchmark_similarity.py
│   └── benchmark_cosine_optimization.py
│
├── configs/
│
├── profiling/
│
├── src/
│   ├── embeddings/
│   │   ├── embedding_matrix.py
│   │   ├── embedding_operations.py
│   │   ├── embedding_pooling.py
│   │   ├── pretrained_embeddings.py
│   │   └── similarity.py
│   │
│   ├── utils/
│   └── __init__.py
│
├── tests/
│   ├── unit_testing/
│   └── integration_testing/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Implemented Components

### 1. Embedding Matrix
- Embedding matrix creation and management.
- Token-to-vector lookup.
- Batch embedding retrieval.
- Embedding dimension and vocabulary size validation.
- Padding index support.
- Embedding initialization strategies.
- Trainable and frozen embedding weights.
- Pretrained embedding weight loading.
- Embedding serialization and deserialization.
- Device management.

### 2. Embedding Initialization
Implemented initialization strategies:
- Normal initialization.
- Uniform initialization.
- Xavier initialization.

### 3. Embedding Operations
Implemented vector operations:
- Addition.
- Subtraction.
- Scalar multiplication.
- Average of embeddings.

### 4. Embedding Pooling
Implemented pooling strategies:
- Mean pooling.
- Max pooling.
- CLS pooling.

### 5. Pretrained Embeddings
- GloVe text embedding loading.
- Vocabulary construction.
- Word-to-ID mapping.
- ID-to-word mapping.
- Embedding retrieval.
- Embedding dimension and vocabulary validation.
- Duplicate word and invalid numerical value checks.

### 6. Embedding Similarity
Implemented similarity and distance calculations:
- Cosine similarity.
- Dot product.
- Euclidean distance.
- Cosine similarity using pre-normalized embeddings.

## Testing

The project includes unit testing and integration testing.

**Unit Testing**
- Embedding matrix validation.
- Embedding operations.
- Pooling strategies.
- Pretrained embedding loading.
- Similarity calculations.
- Error handling and edge cases.

**Integration Testing**
- Embedding pipeline.
- Similarity pipeline.
- Pretrained embedding pipeline.
- Embedding operations pipeline.
- Complete embedding pipeline.

Run unit tests:

```bash
python -m pytest tests/unit_testing/ -v
```

Run integration tests:

```bash
python -m pytest tests/integration_testing/ -v
```

Run all tests:

```bash
python -m pytest tests/ -v
```

## Benchmarking

Performance benchmarking is included for:

- Embedding matrix lookup.
- Batch embedding retrieval.
- Embedding operations.
- Pooling operations.
- Similarity calculations.
- Original versus optimized cosine similarity.

The benchmarks evaluate execution latency and throughput across different batch sizes.

## Profiling and Optimization

Profiling was performed to identify computational bottlenecks.

One optimization explored is pre-normalized cosine similarity.

Instead of repeatedly calculating vector norms during similarity computation, embeddings can be normalized once and reused. For normalized vectors, cosine similarity can be calculated using the dot product.

The optimization was benchmarked against the original cosine similarity implementation and checked for numerical correctness.

## Installation

Clone the repository:

```bash
git clone https://github.com/somi4085/Embedding-Engineering.git
```

Navigate to the project:

```bash
cd Embedding-Engineering
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Goals

- Understand embedding representations and embedding matrices.
- Implement reusable embedding components.
- Work with pretrained embedding weights.
- Perform vector operations and similarity calculations.
- Build reliable unit and integration tests.
- Measure performance across different workloads.
- Identify bottlenecks through profiling.
- Optimize computationally expensive operations.

## Current Status

- Core embedding components: Implemented.
- Unit testing: Completed.
- Integration testing: Completed.
- Benchmarking: Completed.
- Profiling: Completed.
- Cosine similarity optimization: Implemented and correctness validated.
- GitHub repository: Created.
- Deployment: Created

## Author

**Somi**

GitHub: https://github.com/somi4085