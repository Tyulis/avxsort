#pragma once

#include "types.hpp"
#include "compare.hpp"
#include "avx2-length32.hpp"

namespace avxsort::avx2 {
    inline __m256_quad<QuadLayout::any2> comp32(__m256_quad<QuadLayout::reverse> reverse_input, const AVXSortPermutations& permutations) {
        __m256_quad<QuadLayout::direct> comp32_input = transition<QuadLayout::direct> (reverse_input, permutations);
        return comp32(comp32_input, permutations);
    }

    inline __m256_octo<OctoLayout::any2> block64(__m256_octo<OctoLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_octo<OctoLayout::merge64> merge_input  = transition<OctoLayout::merge64> (input, permutations);
        __m256_octo<OctoLayout::merge64> merge_result = level_minmax(merge_input);
        return {comp32(merge_result.quad1, permutations),
                comp32(merge_result.quad2, permutations)};
    }

    inline __m256_octo<OctoLayout::any2> sort_64(__m256_octo<OctoLayout::any2> data, const AVXSortPermutations& permutations) {
        __m256_octo<OctoLayout::any2> merge_input = {sort_32(data.quad1, permutations), sort_32(data.quad2, permutations)};
        __m256_octo<OctoLayout::any2> block64_result = block64(merge_input, permutations);
        return block64_result;
    }

    inline void sort_64(std::array<float, 64>& values, const AVXSortPermutations& permutations) {
        __m256_octo<OctoLayout::any2> input  = load_array(values, permutations);
        __m256_octo<OctoLayout::any2> output = sort_64(input, permutations);
        store_array(values, output, permutations);
    }
}
