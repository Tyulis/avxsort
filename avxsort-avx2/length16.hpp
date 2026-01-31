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

    inline __m256_pair<PairLayout::any2> comp4(__m256_pair<PairLayout::comp4> comp4_input) {
        __m256_pair<PairLayout::comp4> comp4_result = level_minmax(comp4_input);
        __m256_pair<PairLayout::any2>  comp2_input  = transition<PairLayout::any2> (comp4_result);
        return comp2(comp2_input);
    }

    inline __m256_pair<PairLayout::any2> comp8(__m256_pair<PairLayout::comp8> comp8_input) {
        __m256_pair<PairLayout::comp8> comp8_result = level_minmax(comp8_input);
        __m256_pair<PairLayout::comp4> comp4_input  = transition<PairLayout::comp4> (comp8_result);
        return comp4(comp4_input);
    }

    inline __m256_pair<PairLayout::any2> comp16(__m256_pair<PairLayout::direct> comp16_input) {
        __m256_pair<PairLayout::direct> comp16_result = level_minmax(comp16_input);
        __m256_pair<PairLayout::comp8> comp8_input = transition<PairLayout::comp8> (comp16_result);
        return comp8(comp8_input);
    }

    inline __m256_pair<PairLayout::any2> block2(__m256_pair<PairLayout::any2> input) {
        return comp2(input);
    }

    inline __m256_pair<PairLayout::any2> block4(__m256_pair<PairLayout::any2> input) {
        __m256_pair<PairLayout::merge4> merge_input  = transition<PairLayout::merge4> (input);
        __m256_pair<PairLayout::merge4> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::any2>   comp2_input  = transition<PairLayout::any2> (merge_result);
        return level_minmax(comp2_input);
    }

    inline __m256_pair<PairLayout::any2> block8(__m256_pair<PairLayout::any2> input) {
        __m256_pair<PairLayout::merge8> merge_input  = transition<PairLayout::merge8> (input);
        __m256_pair<PairLayout::merge8> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::comp4>  comp4_input  = transition<PairLayout::comp4> (merge_result);
        return comp4(comp4_input);
    }

    inline __m256_pair<PairLayout::any2> block16(__m256_pair<PairLayout::any2> input) {
        __m256_pair<PairLayout::merge16> merge_input  = transition<PairLayout::merge16> (input);
        __m256_pair<PairLayout::merge16> merge_result = level_minmax(merge_input);
        __m256_pair<PairLayout::comp8>   comp8_input  = transition<PairLayout::comp8> (merge_result);
        return comp8(comp8_input);
    }

    inline __m256_pair<PairLayout::any2> sort_16(__m256_pair<PairLayout::any2> input) {
        __m256_pair<PairLayout::any2> block2_result  = block2 (input);
        __m256_pair<PairLayout::any2> block4_result  = block4 (block2_result);
        __m256_pair<PairLayout::any2> block8_result  = block8 (block4_result);
        __m256_pair<PairLayout::any2> block16_result = block16(block8_result);
        return block16_result;
    }

    inline void sort_16(std::array<float, 16>& values) {
        __m256_pair<PairLayout::any2> input  = load_array(values);
        __m256_pair<PairLayout::any2> output = sort_16(input);
        store_array(values, output);
    }
}
