#pragma once

#include <immintrin.h>

#include "types.hpp"

namespace avxsort::avx2 {
    template <PairLayout layout>
    inline __m256_pair<layout> level_minmax(__m256 left, __m256 right) {
        return {_mm256_min_ps(left, right), _mm256_max_ps(left, right)};
    }

    template <PairLayout layout>
    inline __m256_pair<layout> level_minmax(__m256_pair<layout> data) {
        return level_minmax<layout> (data.left, data.right);
    }

    template <QuadLayout layout>
    inline __m256_quad<layout> level_minmax(__m256_quad<layout> data) {
        using layouts = pair_layouts<layout>;
        __m256_pair<layouts::pair1> left_result  = level_minmax<layouts::pair1> (data.pair1.left,  data.pair2.left);
        __m256_pair<layouts::pair2> right_result = level_minmax<layouts::pair2> (data.pair1.right, data.pair2.right);
        return {{left_result.left, right_result.left}, {left_result.right, right_result.right}};
    }

    template <OctoLayout layout>
    inline __m256_octo<layout> level_minmax(__m256_octo<layout> data) {
        using layouts = quad_layouts<layout>;
        using layouts_quad1 = pair_layouts<layouts::quad1>;

        __m256_pair<layouts_quad1::pair1> result_left         = level_minmax<layouts_quad1::pair1> (data.quad1.pair1.left,  data.quad2.pair1.left);
        __m256_pair<layouts_quad1::pair1> result_center_left  = level_minmax<layouts_quad1::pair2> (data.quad1.pair1.right, data.quad2.pair1.right);
        __m256_pair<layouts_quad1::pair2> result_center_right = level_minmax<layouts_quad1::pair1> (data.quad1.pair2.left,  data.quad2.pair2.left);
        __m256_pair<layouts_quad1::pair2> result_right        = level_minmax<layouts_quad1::pair2> (data.quad1.pair2.right, data.quad2.pair2.right);
        return {{{result_left.left,  result_center_left.left},  {result_center_right.left,  result_right.left}},
                {{result_left.right, result_center_left.right}, {result_center_right.right, result_right.right}}};
    }
}
