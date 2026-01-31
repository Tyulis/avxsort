#include "avx2-length16.hpp"
#include "avx2-length32.hpp"
#include "avx2-length64.hpp"

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values) {
        sort_16(values);
    }

    void sort(std::array<float, 32>& values) {
        sort_32(values);
    }

    void sort(std::array<float, 64>& values) {
        sort_64(values);
    }
}
