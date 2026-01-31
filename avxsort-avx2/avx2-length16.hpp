#pragma once

#include <array>
#include <immintrin.h>

#include "types.hpp"

namespace avxsort::avx2 {
    template <Layout to, Layout from> __m256_pair<to> transition(__m256_pair<from> data, const AVXSortPermutations& permutations);

    template<> inline __m256_pair<Layout::any2> transition(__m256_pair<Layout::comp16> data, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 ->  0  2  4  6  8 10 12 14
        // right :  8  9 10 11 12 13 14 15 ->  1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 permuted_left  = _mm256_permutevar8x32_ps(left,  permutations.comp16_to_any2);  // 0  2  4  6  1  3  5  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(right, permutations.comp16_to_any2);  // 8 10 12 14  9 11 13 15

        __m256 swapped_left  = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00100000);  //  0 2 4 6 8 10 12 14
        __m256 swapped_right = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00110001);  //  1 3 5 7 9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<Layout::comp16> transition(__m256_pair<Layout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 8  9 10 11 12 13 14 15
        const auto [left, right] = data;
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);  // 0 1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_comp16);  // 8 9 10 11 12 13 14 15
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair<Layout::merge4> transition(__m256_pair<Layout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  4  5  8  9 12 13
        // right : 1  3  5  7  9 11 13 15 -> 3  2  7  6 11 10 15 14
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_2);  // 3  1  7  5 11  9 15 13
        __m256 swapped_left   = _mm256_blend_ps(left, reversed_right, 0b10101010);        // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_blend_ps(left, reversed_right, 0b01010101);        // 3  2  7  6 11 10 15 14
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<Layout::any2> transition(__m256_pair<Layout::merge4> data, const AVXSortPermutations& permutations) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 3  2  7  6 11 10 15 14 -> 1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_blend_ps(left, right, 0b10101010);                         // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_blend_ps(left, right, 0b01010101);                         // 3  1  7  5 11  9 15 13
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_2);  // 1  3  5  7  9 11 13 15
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair<Layout::merge8> transition(__m256_pair<Layout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  8  9 10 11
        // right : 1  3  5  7  9 11 13 15 -> 7  6  5  4 15 14 13 12
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_unpacklo_ps(left, right);                                  // 0  1  2  3  8  9 10 11
        __m256 swapped_right  = _mm256_unpackhi_ps(left, right);                                  // 4  5  6  7 12 13 14 15
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_4);  // 7  6  5  4 15 14 13 12
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair<Layout::comp4> transition(__m256_pair<Layout::merge8> data, const AVXSortPermutations& permutations) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 7  6  5  4 15 14 13 12 -> 2  3  6  7 10 11 14 15
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_4);  // 4  5  6  7 12 13 14 15
        __m256 swapped_left   = _mm256_shuffle_ps(left, reversed_right, 0b01000100);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, reversed_right, 0b11101110);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<Layout::any2> transition(__m256_pair<Layout::comp4> data, const AVXSortPermutations&) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 2  3  6  7 10 11 14 15 -> 1  3  5  7  9 11 13 15
        const auto [left, right] = data;
        __m256 unpacked_left  = _mm256_unpacklo_ps(left, right);                               // 0  2  1  3  8 10  9 11
        __m256 unpacked_right = _mm256_unpackhi_ps(left, right);                               // 4  6  5  7 12 14 13 15
        __m256 swapped_left   = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b01000100);  // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b11101110);  // 1  3  5  7  9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<Layout::merge16> transition(__m256_pair<Layout::any2> data, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 ->  0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 15 14 13 12 11 10  9  8
        const auto [left, right] = data;
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);   //  0  1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_merge16);  // 15 14 13 12 11 10  9  8
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair<Layout::comp8> transition(__m256_pair<Layout::merge16> data, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 -> 0  1  2  3  8  9 10 11
        // right : 15 14 13 12 11 10  9  8 -> 4  5  6  7 12 13 14 15
        const auto [left, right] = data;
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_8);  // 8  9 10 11 12 13 14 15
        __m256 swapped_left  = _mm256_permute2f128_ps(left, reversed_right, 0b00100000);  // 0  1  2  3  8  9 10 11
        __m256 swapped_right = _mm256_permute2f128_ps(left, reversed_right, 0b00110001);  // 4  5  6  7 12 13 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair<Layout::comp4> transition(__m256_pair<Layout::comp8> data, const AVXSortPermutations&) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 4  5  6  7 12 13 14 15 -> 2  3  6  7 10 11 14 15
        const auto [left, right] = data;
        __m256 swapped_left   = _mm256_shuffle_ps(left, right, 0b00010001);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, right, 0b10111011);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }

    template <Layout layout>
    inline __m256_pair<layout> level_minmax(__m256_pair<layout> data) {
        const auto [left, right] = data;
        return {_mm256_min_ps(left, right), _mm256_max_ps(left, right)};
    }

    // Bitonic sorting network blocks : all inputs and outputs are in any2 layout :
    // left  =  0 2 4 6 8 10 12 14
    // right =  1 3 5 7 9 11 13 15

    inline __m256_pair<Layout::any2> block2(__m256_pair<Layout::any2> input) {
        return level_minmax(input);
    }

    inline __m256_pair<Layout::any2> block4(__m256_pair<Layout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<Layout::merge4> merge_input  = transition<Layout::merge4> (input, permutations);
        __m256_pair<Layout::merge4> merge_result = level_minmax(merge_input);
        __m256_pair<Layout::any2>   comp2_input  = transition<Layout::any2> (merge_result, permutations);
        return level_minmax(comp2_input);
    }

    inline __m256_pair<Layout::any2> block8(__m256_pair<Layout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<Layout::merge8> merge_input  = transition<Layout::merge8> (input, permutations);
        __m256_pair<Layout::merge8> merge_result = level_minmax(merge_input);
        __m256_pair<Layout::comp4>  comp4_input  = transition<Layout::comp4> (merge_result, permutations);
        __m256_pair<Layout::comp4>  comp4_result = level_minmax(comp4_input);
        __m256_pair<Layout::any2>   comp2_input  = transition<Layout::any2> (comp4_result, permutations);
        return level_minmax(comp2_input);
    }

    inline __m256_pair<Layout::any2> block16(__m256_pair<Layout::any2> input, const AVXSortPermutations& permutations) {
        __m256_pair<Layout::merge16> merge_input  = transition<Layout::merge16> (input, permutations);
        __m256_pair<Layout::merge16> merge_result = level_minmax(merge_input);
        __m256_pair<Layout::comp8>   comp8_input  = transition<Layout::comp8> (merge_result, permutations);
        __m256_pair<Layout::comp8>   comp8_result = level_minmax(comp8_input);
        __m256_pair<Layout::comp4>   comp4_input  = transition<Layout::comp4> (comp8_result, permutations);
        __m256_pair<Layout::comp4>   comp4_result = level_minmax(comp4_input);
        __m256_pair<Layout::any2>    comp2_input  = transition<Layout::any2> (comp4_result, permutations);
        return level_minmax(comp2_input);
    }

    // Load the values in the array and transition them to level0 layout
    inline __m256_pair<Layout::any2> load_array(const std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        // Load as comp16 layout, then transition to the first block's input layout (any2)
        __m256 left  = _mm256_loadu_ps(values.data());      // 0  1  2  3  4  5  6  7
        __m256 right = _mm256_loadu_ps(values.data() + 8);  // 8  9 10 11 12 13 14 15
        return transition<Layout::any2>(__m256_pair<Layout::comp16>{left, right}, permutations);
    }

    inline void store_array(std::array<float, 16>& values, __m256_pair<Layout::any2> result, const AVXSortPermutations& permutations) {
        // The results are in any2 layout, convert them back to comp16 and store
        __m256_pair<Layout::comp16> output = transition<Layout::comp16> (result, permutations);
        _mm256_storeu_ps(values.data(),     output.left);
        _mm256_storeu_ps(values.data() + 8, output.right);
    }

    inline __m256_pair<Layout::any2> sort_16(__m256_pair<Layout::any2> input, const AVXSortPermutations& permutations) {
        // Everything here is in any2 layout
        __m256_pair<Layout::any2> block2_result  = block2 (input);
        __m256_pair<Layout::any2> block4_result  = block4 (block2_result, permutations);
        __m256_pair<Layout::any2> block8_result  = block8 (block4_result, permutations);
        __m256_pair<Layout::any2> block16_result = block16(block8_result, permutations);
        return block16_result;
    }

    inline void sort_16(std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        __m256_pair<Layout::any2> input  = load_array(values, permutations);
        __m256_pair<Layout::any2> output = sort_16(input, permutations);
        store_array(values, output, permutations);
    }
}
