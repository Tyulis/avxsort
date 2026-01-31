#include "avx2-length16.hpp"

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        // Everything here is in any2 layout
        const auto [input_left,   input_right]   = load_array(values, permutations);
        const auto [block2_left,  block2_right]  = block2 (input_left,  input_right);
        const auto [block4_left,  block4_right]  = block4 (block2_left, block2_right, permutations);
        const auto [block8_left,  block8_right]  = block8 (block4_left, block4_right, permutations);
        const auto [block16_left, block16_right] = block16(block8_left, block8_right, permutations);
        store_array(values, block16_left, block16_right, permutations);
    }

    void sort(std::array<float, 16>& values) {
        AVXSortPermutations permutations;
        sort(values, permutations);
    }
}
