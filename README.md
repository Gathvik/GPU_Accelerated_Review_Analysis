# Amazon Reviews Analysis (CUDA & OpenMP)

In this project, I developed several CUDA and OpenMP programs to analyze a 1.9 GB dataset of Amazon Movies & TV Reviews (approximately 1.7 million records). This was completed as part of my Parallel Computing course (CS F422). My main objective was to implement and compare various parallelization strategies to optimize execution time across both GPU and CPU architectures.

---

## Project Structure

### Top Rated Movies

**`code/cuda_toprated.cu`**  
A baseline CUDA implementation that calculates the top 10 rated movies. It assigns one thread per review and uses global `atomicAdd` for reductions.

**`code/cuda_toprated_optimized.cu`**  
An optimized version of the baseline. To improve performance, I reorganized the memory layout from Array of Structures (AoS) to Structure of Arrays (SoA) for coalesced memory access. I also implemented shared memory caching and used warp-level shuffle primitives (`__shfl_down_sync`) to minimize atomic collisions. This version achieves a **5.6x kernel speedup** over the baseline.

### Sentiment Analysis

**`code/cuda_reviewanalysis.cu`**  
A GPU-based sentiment analyzer. I loaded a custom sentiment lexicon into CUDA constant memory and implemented an FNV-1a hash table for rapid, device-side word lookups.

### Elaborate Reviewers

**`code/c_elaborate.c`**  
A sequential C program designed to identify "elaborate" reviewers (users who frequently write lengthy reviews). It uses a custom djb2 linear-probing hash table to manage reviewer statistics.

**`code/c_elaborate_openmp.c`**  
The OpenMP-parallelized version of the elaborate reviewer search. I used dynamic scheduling and `#pragma omp critical` sections to ensure thread-safe updates to the hash table. This implementation scales well, achieving up to a **10.2x speedup** on 16 threads.

---

## Prerequisites

- GCC (with OpenMP support)
- NVIDIA CUDA Toolkit (`nvcc`)

## Build Instructions

I have provided a `Makefile` to simplify the compilation process. Run `make` in the root directory to build the executables, which will be placed in the `bin/` folder.

```bash
make
# To remove compiled binaries: make clean
```

## Running the Code

> **Note**: Due to GitHub's file size limits, I have not uploaded the original 1.9 GB `dataset.json`. Instead, I have included a smaller `dataset_sample.json` so the code can still be compiled and tested.

You can test the executables with the provided sample data using the following commands:

```bash
# Run baseline CUDA top rated movies
./bin/cuda_toprated dataset_sample.json

# Run optimized CUDA top rated movies
./bin/cuda_toprated_optimized dataset_sample.json

# Run sentiment analysis
./bin/cuda_reviewanalysis dataset_sample.json

# Run sequential elaborate reviewers
./bin/c_elaborate dataset_sample.json

# Run OpenMP elaborate reviewers (the '4' specifies the number of threads)
./bin/c_elaborate_openmp dataset_sample.json 4
```
