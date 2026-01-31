#pragma once

#include <array>

#include "types.hpp"
#include "transitions.hpp"

namespace avxsort::avx2 {
    // Load the values in the array and transition them to level0 layout
    inline __m256_pair<PairLayout::any2> load_array(const std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        // Load as direct layout, then transition to the first block's input layout (any2)
        __m256 left  = _mm256_loadu_ps(values.data());      // 0  1  2  3  4  5  6  7
        __m256 right = _mm256_loadu_ps(values.data() + 8);  // 8  9 10 11 12 13 14 15
        return transition<PairLayout::any2>(__m256_pair<PairLayout::direct>{left, right}, permutations);
    }

    inline void store_array(std::array<float, 16>& values, __m256_pair<PairLayout::any2> result, const AVXSortPermutations& permutations) {
        // The results are in any2 layout, convert them back to direct and store
        __m256_pair<PairLayout::direct> output = transition<PairLayout::direct> (result, permutations);
        _mm256_storeu_ps(values.data(),     output.left);
        _mm256_storeu_ps(values.data() + 8, output.right);
    }

    // Load the values in the array and transition them to level0 layout
    inline __m256_quad<QuadLayout::any2> load_array(const std::array<float, 32>& values, const AVXSortPermutations& permutations) {
        // Load as direct layout, then transition to the first block's input layout (any2)
        __m256_quad<QuadLayout::direct> input = {
            {_mm256_loadu_ps(values.data()),      _mm256_loadu_ps(values.data() +  8)},
            {_mm256_loadu_ps(values.data() + 16), _mm256_loadu_ps(values.data() + 24)},
        };
        return transition<QuadLayout::any2>(input, permutations);
    }

    inline void store_array(std::array<float, 32>& values, __m256_quad<QuadLayout::any2> result, const AVXSortPermutations& permutations) {
        // The results are in any2 layout, convert them back to direct and store
        __m256_quad<QuadLayout::direct> output = transition<QuadLayout::direct> (result, permutations);
        _mm256_storeu_ps(values.data(),      output.pair1.left);
        _mm256_storeu_ps(values.data() + 8,  output.pair1.right);
        _mm256_storeu_ps(values.data() + 16, output.pair2.left);
        _mm256_storeu_ps(values.data() + 24, output.pair2.right);
    }

    // Load the values in the array and transition them to level0 layout
    inline __m256_octo<OctoLayout::any2> load_array(const std::array<float, 64>& values, const AVXSortPermutations& permutations) {
        // Load as direct layout, then transition to the first block's input layout (any2)
        __m256_octo<OctoLayout::direct> input = {
            {{_mm256_loadu_ps(values.data()),      _mm256_loadu_ps(values.data() +  8)},
             {_mm256_loadu_ps(values.data() + 16), _mm256_loadu_ps(values.data() + 24)}},
            {{_mm256_loadu_ps(values.data() + 32), _mm256_loadu_ps(values.data() + 40)},
             {_mm256_loadu_ps(values.data() + 48), _mm256_loadu_ps(values.data() + 56)}},
        };
        return transition<OctoLayout::any2>(input, permutations);
    }

    inline void store_array(std::array<float, 64>& values, __m256_octo<OctoLayout::any2> result, const AVXSortPermutations& permutations) {
        // The results are in any2 layout, convert them back to direct and store
        __m256_octo<OctoLayout::direct> output = transition<OctoLayout::direct> (result, permutations);
        _mm256_storeu_ps(values.data(),      output.quad1.pair1.left);
        _mm256_storeu_ps(values.data() + 8,  output.quad1.pair1.right);
        _mm256_storeu_ps(values.data() + 16, output.quad1.pair2.left);
        _mm256_storeu_ps(values.data() + 24, output.quad1.pair2.right);
        _mm256_storeu_ps(values.data() + 32, output.quad2.pair1.left);
        _mm256_storeu_ps(values.data() + 40, output.quad2.pair1.right);
        _mm256_storeu_ps(values.data() + 48, output.quad2.pair2.left);
        _mm256_storeu_ps(values.data() + 56, output.quad2.pair2.right);
    }
}
