#pragma once

#include <xmmintrin.h>

#include "types.hpp"

namespace avxsort::sse {
    // -------- Pair transitions
    template <PairLayout to, PairLayout from> __m128_pair<to> transition(__m128_pair<from> data);

    template<> inline __m128_pair<PairLayout::any2> transition(__m128_pair<PairLayout::direct> data) {
        // left  :  0  1  2  3 ->  0  2  4  6
        // right :  4  5  6  7 ->  1  3  5  7
        __m128 swapped_left  = _mm_shuffle_ps(data.left, data.right, 0b10001000);
        __m128 swapped_right = _mm_shuffle_ps(data.left, data.right, 0b11011101);
        return {swapped_left, swapped_right};
    }

    template<> inline __m128_pair<PairLayout::direct> transition(__m128_pair<PairLayout::any2> data) {
        // left  : 0  2  4  6 -> 0  1  2  3
        // right : 1  3  5  7 -> 4  5  6  7
        __m128 unpacked_left  = _mm_unpacklo_ps(data.left, data.right);
        __m128 unpacked_right = _mm_unpackhi_ps(data.left, data.right);
        return {unpacked_left, unpacked_right};
    }

    template<> inline __m128_pair<PairLayout::merge4> transition(__m128_pair<PairLayout::any2> data) {
        // left  : 0  2  4  6 -> 0  1  4  5
        // right : 1  3  5  7 -> 3  2  7  6
        __m128_pair<PairLayout::direct> direct = transition<PairLayout::direct> (data);
        __m128 swapped_left   = _mm_shuffle_ps(direct.left, direct.right, 0b01000100);
        __m128 swapped_right  = _mm_shuffle_ps(direct.left, direct.right, 0b10111011);
        return {swapped_left, swapped_right};
    }

    template<> inline __m128_pair<PairLayout::any2> transition(__m128_pair<PairLayout::merge4> data) {
        // left  : 0  1  4  5 -> 0  2  4  6
        // right : 3  2  7  6 -> 1  3  5  7
        __m128 direct_left   = _mm_shuffle_ps(data.left, data.right, 0b00010100);  // 0  1  2  3
        __m128 direct_right  = _mm_shuffle_ps(data.left, data.right, 0b10111110);  // 4  5  6  7
        return transition<PairLayout::any2> (__m128_pair<PairLayout::direct> {direct_left, direct_right});
    }

    template<> inline __m128_pair<PairLayout::merge8> transition(__m128_pair<PairLayout::any2> data) {
        // left  : 0  2  4  6 -> 0  1  2  3
        // right : 1  3  5  7 -> 7  6  5  4
        __m128_pair<PairLayout::direct> direct = transition<PairLayout::direct> (data);
        __m128 reversed_right = _mm_shuffle_ps(direct.right, direct.right, 0b00011011);
        return {direct.left, reversed_right};
    }

    template<> inline __m128_pair<PairLayout::comp4> transition(__m128_pair<PairLayout::merge8> data) {
        // left  : 0  1  2  3 -> 0  1  4  5
        // right : 7  6  5  4 -> 2  3  6  7
        __m128 swapped_left   = _mm_shuffle_ps(data.left, data.right, 0b10110100);
        __m128 swapped_right  = _mm_shuffle_ps(data.left, data.right, 0b00011110);
        return {swapped_left, swapped_right};
    }

    template<> inline __m128_pair<PairLayout::any2> transition(__m128_pair<PairLayout::comp4> data) {
        // left  : 0  1  4  5 -> 0  2  4  6
        // right : 2  3  6  7 -> 1  3  5  7
        const auto [left, right] = data;
        __m128 unpacked_left  = _mm_unpacklo_ps(left, right);  // 0  2  1  3
        __m128 unpacked_right = _mm_unpackhi_ps(left, right);  // 4  6  5  7
        __m128 swapped_left   = _mm_shuffle_ps(unpacked_left, unpacked_right, 0b01000100);  // 0  2  4  6
        __m128 swapped_right  = _mm_shuffle_ps(unpacked_left, unpacked_right, 0b11101110);  // 1  3  5  7
        return {swapped_left, swapped_right};
    }
}
