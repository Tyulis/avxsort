#pragma once

#include <array>

#include "types.hpp"
#include "transitions.hpp"

namespace avxsort::sse {
    // Load the values in the array and transition them to level0 layout
    inline __m128_pair<PairLayout::any2> load_array(const std::array<float, 8>& values) {
        // Load as direct layout, then transition to the first block's input layout (any2)
        __m128 left  = _mm_loadu_ps(values.data());      // 0 1 2 3
        __m128 right = _mm_loadu_ps(values.data() + 4);  // 4 5 6 7
        return transition<PairLayout::any2>(__m128_pair<PairLayout::direct>{left, right});
    }

    inline void store_array(std::array<float, 8>& values, __m128_pair<PairLayout::any2> result) {
        // The results are in any2 layout, convert them back to direct and store
        __m128_pair<PairLayout::direct> output = transition<PairLayout::direct> (result);
        _mm_storeu_ps(values.data(),     output.left);
        _mm_storeu_ps(values.data() + 4, output.right);
    }
}
