#pragma once

#include <xmmintrin.h>

namespace avxsort::sse {
    enum class PairLayout {
        any2,     // left  :  0  2  4  6  Same for merge and comp
                  // right :  1  3  5  7
        merge4,   // left  :  0  1  4  5
                  // right :  3  2  7  6
        merge8,   // left  :  0  1  2  3
                  // right :  7  6  5  4
        comp4,    // left  :  0  1  4  5
                  // right :  2  3  6  7
        direct,   // left  :  0  1  2  3  Input-output format
                  // right :  4  5  6  7
    };

    template <PairLayout layout> struct __m128_pair {
        __m128 left;
        __m128 right;

        template <PairLayout cast_layout>
        explicit operator __m128_pair<cast_layout>() const {
            return {left, right};
        }
    };
}
