#pragma once

#include <array>
#include <immintrin.h>

#include "io.hpp"
#include "types.hpp"
#include "compare.hpp"
#include "transitions.hpp"

namespace avxsort::avx2 {
    inline __m256_pair<PairLayout::any2> comp2(__m256_pair<PairLayout::any2> input) {
        return level_minmax(input);
    }

    inline __m256_pair<PairLayout::any2> comp4(__m256_pair<PairLayout::comp4> comp4_input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::comp4> comp4_result = level_minmax(comp4_input);
        __m256_pair<PairLayout::any2>  comp2_input  = transition<PairLayout::any2> (comp4_result, permutations);
        return comp2(comp2_input);
    }

    inline __m256_pair<PairLayout::any2> comp8(__m256_pair<PairLayout::comp8> comp8_input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::comp8> comp8_result = level_minmax(comp8_input);
        __m256_pair<PairLayout::comp4> comp4_input  = transition<PairLayout::comp4> (comp8_result, permutations);
        return comp4(comp4_input, permutations);
    }

    inline __m256_pair<PairLayout::any2> comp16(__m256_pair<PairLayout::direct> comp16_input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::direct> comp16_result = level_minmax(comp16_input);
        __m256_pair<PairLayout::comp8> comp8_input = transition<PairLayout::comp8> (comp16_result, permutations);
        return comp8(comp8_input, permutations);
    }

    inline __m256_pair<PairLayout::any2> block2(__m256_pair<PairLayout::any2> input) {
        return comp2(input);
    }

    inline __m256_pair<PairLayout::any2> block4(__m256_pair<PairLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::merge4> merge_input  = transition<PairLayout::merge4> (input, permutations);
        __m256_pair<PairLayout::merge4> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::any2>   comp2_input  = transition<PairLayout::any2> (merge_result, permutations);
        return level_minmax(comp2_input);
    }

    inline __m256_pair<PairLayout::any2> block8(__m256_pair<PairLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::merge8> merge_input  = transition<PairLayout::merge8> (input, permutations);
        __m256_pair<PairLayout::merge8> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::comp4>  comp4_input  = transition<PairLayout::comp4> (merge_result, permutations);
        return comp4(comp4_input, permutations);
    }

    inline __m256_pair<PairLayout::any2> block16(__m256_pair<PairLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::merge16> merge_input  = transition<PairLayout::merge16> (input, permutations);
        __m256_pair<PairLayout::merge16> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::comp8>   comp8_input  = transition<PairLayout::comp8> (merge_result, permutations);
        return comp8(comp8_input, permutations);
    }

    inline __m256_pair<PairLayout::any2> sort_16(__m256_pair<PairLayout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::any2> block2_result  = block2 (input);
        __m256_pair<PairLayout::any2> block4_result  = block4 (block2_result, permutations);
        __m256_pair<PairLayout::any2> block8_result  = block8 (block4_result, permutations);
        __m256_pair<PairLayout::any2> block16_result = block16(block8_result, permutations);
        return block16_result;
    }

    inline void sort_16(std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        __m256_pair<PairLayout::any2> input  = load_array(values, permutations);
        __m256_pair<PairLayout::any2> output = sort_16(input, permutations);
        store_array(values, output, permutations);
    }
}
