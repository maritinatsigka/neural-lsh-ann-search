# Neural LSH for Approximate Nearest Neighbor Search

**Course:** Software Development for Algorithmic Problems  
**Semester:** Winter 2025–2026  

This repository is a continuation of the previous project, [approximate-nearest-neighbor-search](https://github.com/maritinatsigka/approximate-nearest-neighbor-search).

In particular, this project reuses the **IVFFlat implementation** from Project 1 in order to efficiently construct the k-NN graph required by Neural LSH. Using IVFFlat allows scalable approximate k-NN graph construction, which is a critical first step in the Neural LSH pipeline.

---

## Overview

This project implements **Neural LSH**, a modern Approximate Nearest Neighbor (ANN) method that combines:

- Graph-based partitioning
- Neural networks (MLP)
- Inverted indexing

The main idea is to **learn an optimized partitioning of the vector space**, so that queries are evaluated only within a small subset of the dataset, significantly reducing search time.

The method is implemented using a two-stage pipeline:

---

## Key Features

- Two-stage Neural LSH pipeline (build + search)
- Graph-based partitioning using KaHIP (on a weighted k-NN graph)
- Neural partition prediction with an MLP (PyTorch)
- Candidate-restricted search (multi-probe)
- Evaluation on MNIST and SIFT datasets
- Metrics: AF, Recall@N, QPS, and timing analysis

---

## Notes

- The implementation has been fully tested and executes correctly for both MNIST and SIFT datasets.
- Due to the large size of output files, no result files are included in the repository.

---

## Pipeline

### 1. Build Stage (`nlsh_build.py`)

- Construct an approximate **k-NN graph** using IVFFlat (from Project 1)
- Symmetrize the graph and assign edge weights
- Partition the graph into `m` balanced parts using **KaHIP**
- Train an **MLP classifier (PyTorch)** to predict the partition label of each vector
- Build an **inverted file (bins → point IDs)**

**Outputs:**
- Trained model (`.pth`)
- Inverted index (`.npz`)

---

### 2. Search Stage (`nlsh_search.py`)

For each query vector `q`:

1. Predict probabilities over partitions using the MLP  
2. Select top-`T` most likely partitions (multi-probe)  
3. Collect candidate points from selected bins  
4. Perform exact search on the candidate set, while also computing full brute-force search for evaluation.

---

## Evaluation Metrics

The method is evaluated on:

- **MNIST** (784-dimensional vectors)
- **SIFT** (128-dimensional vectors)

Metrics:

- Average Approximation Factor (AF)
- Recall@N
- Queries Per Second (QPS)
- Average approximate and exact search time

Results are directly comparable with the methods from Project 1:
- LSH
- Hypercube
- IVFFlat
- IVFPQ

---

## Project Structure

```text
.
├── project1/
│   ├── Makefile
│   ├── include/
│   │   ├── cli.hpp
│   │   ├── dataset.hpp
│   │   ├── ivfflat.hpp
│   │   └── utils.hpp
│   └── src/
│       ├── dataset.cpp
│       ├── ivfflat.cpp
│       ├── main.cpp
│       └── utils.cpp
├── src/
│   ├── dataset_parser.py
│   ├── graph_utils.py
│   ├── models.py
│   ├── nlsh_build.py
│   └── nlsh_search.py
└── README.md
```

## Python Modules

### `dataset_parser.py`
Handles dataset loading:

- Supports **MNIST** and **SIFT** formats  
- Returns data as NumPy arrays  

Key functions:
- `load_dataset(path, data_type)`
- `load_queries(path, data_type)`

---

### `graph_utils.py`
Utilities for k-NN graph construction and partitioning:

- Builds an approximate k-NN graph using the IVFFlat executable (Project 1)
- Symmetrizes graph and assigns edge weights
- Converts graph to CSR format for **KaHIP**
- Performs graph partitioning into `m` parts

---

### `models.py`
Defines and trains the Neural LSH model:

- Implements a configurable **MLP classifier**
- Supports multiple hidden layers
- Trained using **Adam optimizer** and **CrossEntropyLoss**

---

### `nlsh_build.py`
Build stage of Neural LSH:

- Loads dataset
- Constructs k-NN graph
- Applies graph partitioning (KaHIP)
- Trains MLP model
- Builds inverted index (bins → points)
- Saves:
  - trained model (`.pth`)
  - index structure (`.npz`)

---

### `nlsh_search.py`
Search stage of Neural LSH:

- Loads trained model and index
- Predicts top-`T` candidate bins
- Performs approximate search within candidates
- Computes exact search for evaluation
- Reports performance metrics (AF, Recall, QPS)

---

## C++ Component (`project1/`)

The `project1/` directory contains the C++ implementation of **IVFFlat** from Project 1, which is used during the build stage to construct the k-NN graph required by Neural LSH.

It includes:

- dataset loading utilities for **MNIST** and **SIFT**
- an **IVFFlat** index implementation
- distance and brute-force helper functions
- a command-line executable used for approximate k-NN graph construction

---

## Dependencies

The project requires the following Python libraries:

- `numpy`
- `torch`
- `kahip`

Install the required Python libraries:

```bash
pip install numpy torch kahip
```

---

## Build Instructions

### Build the Neural LSH index

General command:
```bash
python src/nlsh_build.py \
  -d <path/to/data> \
  -i <index_prefix> \
  -type <mnist|sift> \
  --knn 15 \
  -m 100 \
  --layers 3 \
  --nodes 64 \
  --epochs 10 \
  --batch_size 128 \
  --lr 1e-3 \
  --seed 1
```
**Note:**
The `search` executable inside `project1/` must be compiled using the provided Makefile before running the build stage.

**Parameters**
- `-d` : dataset file (e.g. MNIST or SIFT)
- `-i` : index prefix (output files)
- `-type` : `mnist` or `sift`
- `--knn` : number of neighbors for the k-NN graph
- `-m` : number of partitions (bins)
- `--layers`, `--nodes` : MLP architecture
- `--epochs`, `--batch_size`, `--lr` : training hyperparameters
- `--kclusters`, `--nprobe` : IVFFlat parameters
- `--search_exec` : path to the compiled C++ `search` executable

---

### Example Build Commands

- MNIST
```bash
python src/nlsh_build.py \
  -d data/mnist/train-images-idx3-ubyte \
  -i nlsh_mnist_full \
  -type mnist \
  --knn 15 \
  -m 100 \
  --layers 3 \
  --nodes 64 \
  --epochs 10 \
  --batch_size 128 \
  --lr 1e-3 \
  --seed 1
```
- SIFT
```bash
python src/nlsh_build.py \
  -d data/sift/sift_base_50k.fvecs \
  -i nlsh_sift_subset \
  -type sift \
  --knn 15 \
  -m 100 \
  --layers 3 \
  --nodes 64 \
  --epochs 10 \
  --batch_size 128 \
  --lr 1e-3 \
  --seed 1
```

---

### Search Instructions

General command:
```bash
python src/nlsh_search.py \
  -d <path/to/data> \
  -q <path/to/queries> \
  -i <index_prefix> \
  -o <output_file.txt> \
  -type <mnist|sift> \
  -N <k> \
  -T <T> \
  -range true \
  --layers 3 \
  --nodes 64 \
  --seed 1
```

### Example Search Commands

- MNIST 
```bash
python src/nlsh_search.py \
  -d data/mnist/train-images-idx3-ubyte \
  -q data/mnist/t10k-images-idx3-ubyte \
  -i nlsh_mnist_full \
  -o outputs/mnist_results.txt \
  -type mnist \
  -N 5 \
  -T 5 \
  -range true \
  --layers 3 \
  --nodes 64 \
  --seed 1
```

- SIFT
```bash
python src/nlsh_search.py \
  -d data/sift/sift_base_50k.fvecs \
  -q data/sift/sift_query_1k.fvecs \
  -i nlsh_sift_subset \
  -o outputs/sift_results.txt \
  -type sift \
  -N 10 \
  -T 8 \
  -range true \
  --layers 3 \
  --nodes 64 \
  --seed 1
```

**Important Parameters:**
- `-d` : the same training set used during the build stage  
- `-q` : query file (e.g. MNIST or SIFT queries)  
- `-i` : index prefix (must match the build stage)
- `-o` : output file for storing results  
- `-N` : number of nearest neighbors to return 
- `-T` : number of bins to probe per query (trade-off between recall and speed)  
- `-range` : if `true`, computes Recall@R using range search  
- `--layers`, `--nodes`, `--seed` : must match the build configuration  
- `-R`: radius for range search (default: 2000 for MNIST, 2800 for SIFT)

---

## Output Format

Each output file contains:

- For each query:
  - approximate k-NN results
  - `distanceApproximate` and `distanceTrue`
  - list of R-near neighbors

- Final metrics:
  - Average AF
  - Recall@N
  - QPS
  - tApproximateAverage
  - tTrueAverage

Additionally, `Recall@R` is printed in the terminal when range search is enabled.

---
