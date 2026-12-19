# Sample: Parallel Histogram with Atomics (Python)

## Description

Compute histograms on the GPU using atomic operations to handle concurrent updates from multiple threads. This sample demonstrates the modern **cuda.core API** for kernel compilation and launch, comparing three approaches:

1. **Global Atomics** - All threads atomically update a single global histogram
2. **Privatized Histograms** - Each block uses shared memory, then merges to global
3. **Warp Aggregation** - Lanes targeting the same bin elect one lane to update it

## What You'll Learn

- Compiling CUDA C kernels with `cuda.core.Program`
- Configuring kernel launches with `cuda.core.LaunchConfig`
- Launching kernels with `cuda.core.launch()`
- Using **atomic operations** (`atomicAdd`) for thread-safe updates
- Optimizing with **shared memory privatization**
- GPU timing with `cuda.core` Events

## Key Concepts

### Atomic Operations

When multiple threads update the same histogram bin, a race condition occurs. Atomic operations ensure thread-safe updates:

```cuda
atomicAdd(&histogram[data[i]], 1);  // Thread-safe increment
```

### Comparing Atomic Updates

| Approach | Pros | Cons |
|----------|------|------|
| Global | Simple | High contention on popular bins |
| Privatized | Fewer global updates | Extra shared memory, synchronization |
| Warp aggregated | One global update per distinct bin among participating lanes | Extra matching work for widely distributed inputs |

`__match_any_sync` groups lanes by input value. The first lane of each group
adds the group's population count. For example, a full warp reading just
four distinct values can issue four atomic updates instead of 32. With
256 uniformly sampled bins, there are usually fewer duplicates. Compare
both distributions on your GPU before choosing a strategy.

## Key APIs

### From `cuda.core`:

- `Device` - Device management and context
- `Program` - Compile CUDA C source code
- `ProgramOptions` - Set architecture, optimization flags
- `LaunchConfig` - Configure grid and block dimensions
- `launch()` - Launch compiled kernel
- `Stream` - Async stream management
- `EventOptions` - Configure events for GPU timing
- `stream.record()` - Record events for timing

### From `cupy`:

- `cp.random.randint()` - Generate random data directly on GPU
- `cp.zeros()` - Allocate zeroed GPU arrays

### CUDA Atomic Functions (in kernel):

- `atomicAdd()` - Thread-safe addition

## Requirements

### Hardware:
- NVIDIA GPU with CUDA support

### Software:
- CUDA Toolkit 13.0 or newer
- Python 3.10 or newer
- See `requirements.txt` for Python packages

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python parallelHistogram.py
```

## Expected Output

```
============================================================
Parallel Histogram with Atomics (cuda.core)
============================================================

Device: <Your GPU>
Compute Capability: ComputeCapability(major=X, minor=Y)

Compiling CUDA kernels with cuda.core.Program...
  Compiled for architecture: sm_XY

10,000,000 values across 256 bins (100 iterations)
  Global: X.XXX ms
  Privatized: X.XXX ms
  Warp aggregated: X.XXX ms

10,000,000 values across 4 bins (100 iterations)
  Global: X.XXX ms
  Privatized: X.XXX ms
  Warp aggregated: X.XXX ms

Test PASSED
```

## Files

- `parallelHistogram.py` - Main sample using cuda.core
- `README.md` - This file
- `requirements.txt` - Dependencies

## See Also

- [cuda.core Documentation](https://nvidia.github.io/cuda-python/cuda-core/latest/)
- [CUDA Atomic Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#atomics)
- [CUDA Shared Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#shared-memory)
