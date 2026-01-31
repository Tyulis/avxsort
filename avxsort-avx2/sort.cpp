#include "avx2-length16.hpp"
#include "avx2-length32.hpp"

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        sort_16(values, permutations);
    }

    void sort(std::array<float, 16>& values) {
        AVXSortPermutations permutations;
        sort_16(values, permutations);
    }

    void sort(std::array<float, 32>& values, const AVXSortPermutations& permutations) {
        sort_32(values, permutations);
    }

    void sort(std::array<float, 32>& values) {
        AVXSortPermutations permutations;
        sort_32(values, permutations);
    }
}
