#pragma once

#include <array>

#include "types.hpp"
#include "transitions.hpp"

namespace avxsort::sse {
    // Load the values in the array and transition them to level0 layout.
    // For length 4, the upper elements are not referenced so the `direct` layout is invalid, do the transition to any2 manually here
    inline __m128_pair<PairLayout::any2> load_array(const std::array<float, 4>& values) {
        // Load as direct layout, then transition to the first block's input layout (any2)
        __m128 vector = _mm_loadu_ps(values.data());  // 0 1 2 3
        __m128 left   = _mm_shuffle_ps(vector, vector, 0b00001000);
        __m128 right  = _mm_shuffle_ps(vector, vector, 0b00001101);
        return __m128_pair<PairLayout::any2>(left, right);
    }

    inline void store_array(std::array<float, 4>& values, __m128_pair<PairLayout::any2> result) {
        // The results are in any2 layout, convert them back to direct and store
        __m128 vector = _mm_unpacklo_ps(result.left, result.right);
        _mm_storeu_ps(values.data(), vector);
    }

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
