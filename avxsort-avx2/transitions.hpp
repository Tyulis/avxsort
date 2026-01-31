#pragma once

#include "types.hpp"

namespace avxsort::avx2 {
    // -------- Pair transitions
    template <PairLayout to, PairLayout from> __m256_pair<to> transition(__m256_pair<from> data, const AVXSortPermutations& permutations);

    template<> inline __m256_pair<PairLayout::any2> transition(__m256_pair<PairLayout::direct> data, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 ->  0  2  4  6  8 10 12 14
        // right :  8  9 10 11 12 13 14 15 ->  1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 permuted_left  = _mm256_permutevar8x32_ps(left,  permutations.comp16_to_any2);  // 0  2  4  6  1  3  5  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(right, permutations.comp16_to_any2);  // 8 10 12 14  9 11 13 15

        __m256 swapped_left  = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00100000);  //  0 2 4 6 8 10 12 14
        __m256 swapped_right = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00110001);  //  1 3 5 7 9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::direct> transition(__m256_pair<PairLayout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 8  9 10 11 12 13 14 15
        const auto [left, right] = data;
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);  // 0 1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_comp16);  // 8 9 10 11 12 13 14 15
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair<PairLayout::reverse> transition(__m256_pair<PairLayout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 15 14 13 12 11 10  9  8
        // right : 1  3  5  7  9 11 13 15 ->  7  6  5  4  3  2  1  0
        // This is a reversed comp16 layout
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_permute2f128_ps(left, right, 0b00110001);                               //  8 10 12 14  9 11 13 15
        __m256 swapped_right  = _mm256_permute2f128_ps(left, right, 0b00100000);                               //  0  2  4  6  1  3  5  7
        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_reverse_comp16);  // 15 14 13 12 11 10  9  8
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_reverse_comp16);  //  7  6  5  4  3  2  1  0
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair<PairLayout::direct> transition(__m256_pair<PairLayout::reverse> data, const AVXSortPermutations& permutations) {
        // left  : 15 14 13 12 11 10  9  8 -> 0  1  2  3  4  5  6  7
        // right :  7  6  5  4  3  2  1  0 -> 8  9 10 11 12 13 14 15
        __m256 reversed_left  = _mm256_permutevar8x32_ps(data.right, permutations.reverse_8);  // 0  1  2  3  4  5  6  7
        __m256 reversed_right = _mm256_permutevar8x32_ps(data.left,  permutations.reverse_8);  // 8  9 10 11 12 13 14 15
        return {reversed_left, reversed_right};
    }

    template<> inline __m256_pair<PairLayout::merge4> transition(__m256_pair<PairLayout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  4  5  8  9 12 13
        // right : 1  3  5  7  9 11 13 15 -> 3  2  7  6 11 10 15 14
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_2);  // 3  1  7  5 11  9 15 13
        __m256 swapped_left   = _mm256_blend_ps(left, reversed_right, 0b10101010);        // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_blend_ps(left, reversed_right, 0b01010101);        // 3  2  7  6 11 10 15 14
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::any2> transition(__m256_pair<PairLayout::merge4> data, const AVXSortPermutations& permutations) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 3  2  7  6 11 10 15 14 -> 1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_blend_ps(left, right, 0b10101010);                         // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_blend_ps(left, right, 0b01010101);                         // 3  1  7  5 11  9 15 13
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_2);  // 1  3  5  7  9 11 13 15
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair<PairLayout::merge8> transition(__m256_pair<PairLayout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  8  9 10 11
        // right : 1  3  5  7  9 11 13 15 -> 7  6  5  4 15 14 13 12
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_unpacklo_ps(left, right);                                  // 0  1  2  3  8  9 10 11
        __m256 swapped_right  = _mm256_unpackhi_ps(left, right);                                  // 4  5  6  7 12 13 14 15
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_4);  // 7  6  5  4 15 14 13 12
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair<PairLayout::comp4> transition(__m256_pair<PairLayout::merge8> data, const AVXSortPermutations& permutations) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 7  6  5  4 15 14 13 12 -> 2  3  6  7 10 11 14 15
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_4);  // 4  5  6  7 12 13 14 15
        __m256 swapped_left   = _mm256_shuffle_ps(left, reversed_right, 0b01000100);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, reversed_right, 0b11101110);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::any2> transition(__m256_pair<PairLayout::comp4> data, const AVXSortPermutations&) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 2  3  6  7 10 11 14 15 -> 1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 unpacked_left  = _mm256_unpacklo_ps(left, right);                               // 0  2  1  3  8 10  9 11
        __m256 unpacked_right = _mm256_unpackhi_ps(left, right);                               // 4  6  5  7 12 14 13 15
        __m256 swapped_left   = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b01000100);  // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b11101110);  // 1  3  5  7  9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::merge16> transition(__m256_pair<PairLayout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 ->  0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 15 14 13 12 11 10  9  8
        const auto [left, right] = data;
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);          //  0  1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_reverse_comp16);  // 15 14 13 12 11 10  9  8
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair<PairLayout::comp8> transition(__m256_pair<PairLayout::merge16> data, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 -> 0  1  2  3  8  9 10 11
        // right : 15 14 13 12 11 10  9  8 -> 4  5  6  7 12 13 14 15
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_8);  // 8  9 10 11 12 13 14 15
        __m256 swapped_left  = _mm256_permute2f128_ps(left, reversed_right, 0b00100000);  // 0  1  2  3  8  9 10 11
        __m256 swapped_right = _mm256_permute2f128_ps(left, reversed_right, 0b00110001);  // 4  5  6  7 12 13 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::comp8> transition(__m256_pair<PairLayout::direct> data, const AVXSortPermutations&) {
        // left  :  0  1  2  3  4  5  6  7 -> 0  1  2  3  8  9 10 11
        // right :  8  9 10 11 12 13 14 15 -> 4  5  6  7 12 13 14 15
        const auto [left, right] = data;
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  1  2  3  8  9 10 11
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 4  5  6  7 12 13 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<PairLayout::comp4> transition(__m256_pair<PairLayout::comp8> data, const AVXSortPermutations&) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 4  5  6  7 12 13 14 15 -> 2  3  6  7 10 11 14 15
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_shuffle_ps(left, right, 0b00010001);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, right, 0b10111011);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }


    // -------- Quad transitions

    template <QuadLayout to, QuadLayout from> __m256_quad<to> transition(__m256_quad<from> data, const AVXSortPermutations& permutations);

    template<> inline __m256_quad<QuadLayout::any2> transition(__m256_quad<QuadLayout::direct> data, const AVXSortPermutations& permutations) {
        return {transition<PairLayout::any2>(data.pair1, permutations),
                transition<PairLayout::any2>(data.pair2, permutations)};
    }

    template<> inline __m256_quad<QuadLayout::direct> transition(__m256_quad<QuadLayout::any2> data, const AVXSortPermutations& permutations) {
        return {transition<PairLayout::direct>(data.pair1, permutations),
                transition<PairLayout::direct>(data.pair2, permutations)};
    }

    template<> inline __m256_quad<QuadLayout::direct> transition(__m256_quad<QuadLayout::reverse> data, const AVXSortPermutations& permutations) {
        return {transition<PairLayout::direct>(data.pair1, permutations),
                transition<PairLayout::direct>(data.pair2, permutations)};
    }

    template<> inline __m256_quad<QuadLayout::reverse> transition(__m256_quad<QuadLayout::any2> data, const AVXSortPermutations& permutations) {
        return {transition<PairLayout::reverse>(data.pair2, permutations),
                transition<PairLayout::reverse>(data.pair1, permutations)};
    }

    template<> inline __m256_quad<QuadLayout::merge32> transition(__m256_quad<QuadLayout::any2> data, const AVXSortPermutations& permutations) {
        return {transition<PairLayout::direct>  (data.pair1, permutations),
            transition<PairLayout::reverse> (data.pair2, permutations)};
    }


    // -------- Octo transitions

    template <OctoLayout to, OctoLayout from> __m256_octo<to> transition(__m256_octo<from> data, const AVXSortPermutations& permutations);

    template<> inline __m256_octo<OctoLayout::any2> transition(__m256_octo<OctoLayout::direct> data, const AVXSortPermutations& permutations) {
        return {transition<QuadLayout::any2>(data.quad1, permutations),
                transition<QuadLayout::any2>(data.quad2, permutations)};
    }

    template<> inline __m256_octo<OctoLayout::direct> transition(__m256_octo<OctoLayout::any2> data, const AVXSortPermutations& permutations) {
        return {transition<QuadLayout::direct>(data.quad1, permutations),
                transition<QuadLayout::direct>(data.quad2, permutations)};
    }

    template<> inline __m256_octo<OctoLayout::merge64> transition(__m256_octo<OctoLayout::any2> data, const AVXSortPermutations& permutations) {
        return {transition<QuadLayout::direct> (data.quad1, permutations),
                transition<QuadLayout::reverse>(data.quad2, permutations)};
    }
}
