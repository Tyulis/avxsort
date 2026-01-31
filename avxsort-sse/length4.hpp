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

    inline __m128_pair<PairLayout::any2> block2(__m128_pair<PairLayout::any2> input) {
        return comp2(input);
    }

    inline __m128_pair<PairLayout::any2> block4(__m128_pair<PairLayout::any2> input) {
        __m128_pair<PairLayout::merge4> merge_input  = transition<PairLayout::merge4> (input);
        __m128_pair<PairLayout::merge4> merge_result = level_minmax(merge_input);
        __m128_pair<PairLayout::any2>   comp2_input  = transition<PairLayout::any2> (merge_result);
        return level_minmax(comp2_input);
    }

    inline __m128_pair<PairLayout::any2> sort_4(__m128_pair<PairLayout::any2> input) {
        __m128_pair<PairLayout::any2> block2_result  = block2(input);
        __m128_pair<PairLayout::any2> block4_result  = block4(block2_result);
        return block4_result;
    }

    inline void sort_4(std::array<float, 4>& values) {
        __m128_pair<PairLayout::any2> input  = load_array(values);
        __m128_pair<PairLayout::any2> output = sort_4(input);
        store_array(values, output);
    }
}
