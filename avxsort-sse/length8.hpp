#pragma once

#include <array>
#include <xmmintrin.h>

#include "io.hpp"
#include "types.hpp"
#include "compare.hpp"
#include "transitions.hpp"

namespace avxsort::sse {
    inline __m128_pair<PairLayout::any2> comp2(__m128_pair<PairLayout::any2> input) {
        return level_minmax(input);
    }

    inline __m128_pair<PairLayout::any2> comp4(__m128_pair<PairLayout::comp4> comp4_input) {
        __m128_pair<PairLayout::comp4> comp4_result = level_minmax(comp4_input);
        __m128_pair<PairLayout::any2>  comp2_input  = transition<PairLayout::any2> (comp4_result);
        return comp2(comp2_input);
    }

    inline __m128_pair<PairLayout::any2> block2(__m128_pair<PairLayout::any2> input) {
        return comp2(input);
    }

    inline __m128_pair<PairLayout::any2> block4(__m128_pair<PairLayout::any2> input) {
        __m128_pair<PairLayout::merge4> merge_input  = transition<PairLayout::merge4> (input);
        __m128_pair<PairLayout::merge4> merge_result = level_minmax(merge_input);
        __m128_pair<PairLayout::any2>   comp2_input  = transition<PairLayout::any2> (merge_result);
        return level_minmax(comp2_input);
    }

    inline __m128_pair<PairLayout::any2> block8(__m128_pair<PairLayout::any2> input) {
        __m128_pair<PairLayout::merge8> merge_input  = transition<PairLayout::merge8> (input);
        __m128_pair<PairLayout::merge8> merge_result = level_minmax(merge_input);
        __m128_pair<PairLayout::comp4>  comp4_input  = transition<PairLayout::comp4> (merge_result);
        return comp4(comp4_input);
    }

    inline __m128_pair<PairLayout::any2> sort_8(__m128_pair<PairLayout::any2> input) {
        __m128_pair<PairLayout::any2> block2_result  = block2(input);
        __m128_pair<PairLayout::any2> block4_result  = block4(block2_result);
        __m128_pair<PairLayout::any2> block8_result  = block8(block4_result);
        return block8_result;
    }

    inline void sort_8(std::array<float, 8>& values) {
        __m128_pair<PairLayout::any2> input  = load_array(values);
        __m128_pair<PairLayout::any2> output = sort_8(input);
        store_array(values, output);
    }
}
