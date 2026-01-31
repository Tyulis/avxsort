#pragma once

#include <xmmintrin.h>

#include "types.hpp"

namespace avxsort::sse {
    template <PairLayout layout>
    inline __m128_pair<layout> level_minmax(__m128 left, __m128 right) {
        return {_mm_min_ps(left, right), _mm_max_ps(left, right)};
    }

    template <PairLayout layout>
    inline __m128_pair<layout> level_minmax(__m128_pair<layout> data) {
        return level_minmax<layout> (data.left, data.right);
    }
}
