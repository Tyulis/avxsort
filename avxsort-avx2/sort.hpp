#pragma once

#include <array>
#include "types.hpp"

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values, const AVXSortPermutations& permutations);
    void sort(std::array<float, 16>& values);

    void sort(std::array<float, 32>& values, const AVXSortPermutations& permutations);
    void sort(std::array<float, 32>& values);

    void sort(std::array<float, 64>& values, const AVXSortPermutations& permutations);
    void sort(std::array<float, 64>& values);
}
