#pragma once

#include "types.hpp"
#include "compare.hpp"
#include "avx2-length16.hpp"

namespace avxsort::avx2 {
    inline __m256_pair<PairLayout::any2> comp16(__m256_pair<PairLayout::reverse> reverse_input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::direct> comp16_input = transition<PairLayout::direct> (reverse_input, permutations);
        return comp16(comp16_input, permutations);
    }

    inline __m256_quad<QuadLayout::any2> comp32(__m256_quad<QuadLayout::direct> comp32_input, const AVXSortPermutations& permutations) {
        __m256_quad<QuadLayout::direct> comp32_result = level_minmax(comp32_input);
        return {comp16(comp32_result.pair1, permutations),
                comp16(comp32_result.pair2, permutations)};
    }

    inline __m256_quad<QuadLayout::any2> block32(__m256_quad<QuadLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_quad<QuadLayout::merge32> merge_input  = transition<QuadLayout::merge32> (input, permutations);
        __m256_quad<QuadLayout::merge32> merge_result = level_minmax(merge_input);
        return {comp16(merge_result.pair1, permutations),
                comp16(merge_result.pair2, permutations)};
    }

    inline __m256_quad<QuadLayout::any2> sort_32(__m256_quad<QuadLayout::any2> data, const AVXSortPermutations& permutations) {
        __m256_quad<QuadLayout::any2> merge_input = {sort_16(data.pair1, permutations), sort_16(data.pair2, permutations)};
        __m256_quad<QuadLayout::any2> block32_result = block32(merge_input, permutations);
        return block32_result;
    }

    inline void sort_32(std::array<float, 32>& values, const AVXSortPermutations& permutations) {
        __m256_quad<QuadLayout::any2> input  = load_array(values, permutations);
        __m256_quad<QuadLayout::any2> output = sort_32(input, permutations);
        store_array(values, output, permutations);
    }
}
