# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
Parallel Histogram with Atomics using cuda.core

This sample demonstrates GPU histogram computation using atomic operations,
showcasing the modern cuda.core API for:
- Kernel compilation (Program, ProgramOptions)
- Kernel launch configuration (LaunchConfig)
- Stream management (Stream)
- Event timing (EventOptions)

Three histogram approaches are compared:
1. Global Atomics - All threads atomically update global memory
2. Privatized Histograms - Shared memory reduces global atomic contention
3. Warp Aggregation - Lanes with the same bin share one global atomic
"""

import sys

try:
    import cupy as cp
    import numpy as np
    from cuda.core import (
        Device,
        EventOptions,
        LaunchConfig,
        Program,
        ProgramOptions,
        launch,
    )
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install: pip install -r requirements.txt")
    sys.exit(1)


NUM_BINS = 256

# CUDA C source code for the histogram kernels
HISTOGRAM_KERNELS = r"""
// Global Atomics - simple but high contention on popular bins
extern "C" __global__
void histogram_global(const unsigned char* data, unsigned int* histogram, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < n; i += stride) {
        atomicAdd(&histogram[data[i]], 1);
    }
}

// Warp aggregation - useful when many lanes update the same bin.
extern "C" __global__
void histogram_warp(const unsigned char* data, unsigned int* histogram, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int lane = threadIdx.x % warpSize;

    for (int i = idx; i < n; i += stride) {
        unsigned int bin = data[i];
        // The final iteration may contain only part of a warp.
        unsigned int peers = __match_any_sync(__activemask(), bin);
        if (lane == __ffs(peers) - 1)
            atomicAdd(&histogram[bin], __popc(peers));
    }
}

// Privatized - uses shared memory to reduce global atomic contention
extern "C" __global__
void histogram_privatized(const unsigned char* data, unsigned int* histogram, int n) {
    __shared__ unsigned int local_hist[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Initialize shared memory
    for (int i = tid; i < 256; i += blockDim.x)
        local_hist[i] = 0;
    __syncthreads();

    // Accumulate into shared memory (fast)
    for (int i = idx; i < n; i += stride)
        atomicAdd(&local_hist[data[i]], 1);
    __syncthreads();

    // Merge to global (fewer atomics)
    for (int i = tid; i < 256; i += blockDim.x)
        if (local_hist[i] > 0)
            atomicAdd(&histogram[i], local_hist[i]);
}
"""


def main():
    print("=" * 60)
    print("Parallel Histogram with Atomics (cuda.core)")
    print("=" * 60)

    # Initialize device using cuda.core
    device = Device(0)
    device.set_current()
    print(f"\nDevice: {device.name}")
    print(f"Compute Capability: {device.compute_capability}")

    # Create stream using cuda.core
    stream = device.create_stream()

    # Make CuPy use the same stream for correct ordering (avoids null-stream sync)
    cp.cuda.Stream.from_external(stream).use()

    try:
        _run_histogram(device, stream)
    finally:
        cp.cuda.Stream.null.use()  # Restore CuPy to default stream before closing
        stream.close()


def _run_histogram(device, stream):
    """Run histogram computation and benchmarking."""
    # Compile CUDA kernels using cuda.core.Program
    print("\nCompiling CUDA kernels with cuda.core.Program...")
    arch = f"sm_{device.arch}"
    options = ProgramOptions(arch=arch)
    program = Program(HISTOGRAM_KERNELS, code_type="c++", options=options)
    object_code = program.compile("cubin")

    kernels = [
        ("Global", object_code.get_kernel("histogram_global")),
        ("Privatized", object_code.get_kernel("histogram_privatized")),
        ("Warp aggregated", object_code.get_kernel("histogram_warp")),
    ]
    print(f"  Compiled for architecture: {arch}")

    n = 10_000_000
    block_size = 256
    grid_size = min((n + block_size - 1) // block_size, 1024)
    config = LaunchConfig(grid=(grid_size,), block=(block_size,))
    hist_gpu = cp.empty(NUM_BINS, dtype=cp.uint32)
    num_iterations = 100
    event_opts = EventOptions(timing_enabled=True)
    start_event = device.create_event(options=event_opts)
    end_event = device.create_event(options=event_opts)

    # Compare a broad distribution with one where many lanes share a bin.
    for bins in (NUM_BINS, 4):
        print(f"\n{n:,} values across {bins} bins ({num_iterations} iterations)")
        data_gpu = cp.random.randint(0, bins, size=n, dtype=cp.uint8)
        expected = np.bincount(cp.asnumpy(data_gpu), minlength=NUM_BINS)
        args = (data_gpu.data.ptr, hist_gpu.data.ptr, np.int32(n))

        for name, kernel in kernels:
            # Warm up and verify every bin, including the unused ones.
            hist_gpu.fill(0)
            launch(stream, config, kernel, *args)
            if not np.array_equal(expected, cp.asnumpy(hist_gpu)):
                sys.exit(f"  {name} failed verification with {bins} bins")

            stream.record(start_event)
            for _ in range(num_iterations):
                hist_gpu.fill(0)
                launch(stream, config, kernel, *args)
            stream.record(end_event)
            end_event.sync()
            elapsed = (end_event - start_event) / num_iterations
            print(f"  {name}: {elapsed:.3f} ms")

    print("\nTest PASSED")


if __name__ == "__main__":
    main()
