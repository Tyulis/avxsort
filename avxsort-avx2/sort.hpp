#pragma once

#include "avx2-length16.hpp"

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values, const AVXSortPermutations& permutations);
    void sort(std::array<float, 16>& values);
}
