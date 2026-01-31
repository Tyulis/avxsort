# AVXSort

x86-64 SIMD kernels to sort arrays using bitonic sorting networks.
Kernels for lengths ≤ 8 use only SSE, kernels for lengths ≥ 16 require AVX2.

This is organised as two separate libraries, one that can be compiled with only SSE, the other requires AVX2.
Plus an ugly test/benchmark script.

This was a quick-and-dirty experiment to learn a bit of x86 SIMD, but the libraries should be fairly usable.

To compile, use CMake with `mkdir build ; cd build ; cmake .. ; make`, or just compile `avxsort-.../sort.cpp` with `-msse -mavx -mavx2` as needed and include `avxsort-.../sort.hpp`.
