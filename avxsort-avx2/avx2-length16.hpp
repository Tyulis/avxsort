# pragma once

#include <array>
#include <immintrin.h>

#include "types.hpp"

// Pre-load the permutations
namespace avxsort::avx2 {
    template <Layout from, Layout to> __m256_pair transition(__m256 left, __m256 right, const AVXSortPermutations& permutations);

    template<> inline __m256_pair transition<Layout::comp16, Layout::any2> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 ->  0  2  4  6  8 10 12 14
        // right :  8  9 10 11 12 13 14 15 ->  1  3  5  7  9 11 13 15
        __m256 permuted_left  = _mm256_permutevar8x32_ps(left,  permutations.comp16_to_any2);  // 0  2  4  6  1  3  5  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(right, permutations.comp16_to_any2);  // 8 10 12 14  9 11 13 15

        __m256 swapped_left  = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00100000);  //  0 2 4 6 8 10 12 14
        __m256 swapped_right = _mm256_permute2f128_ps(permuted_left, permuted_right, 0b00110001);  //  1 3 5 7 9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair transition<Layout::any2, Layout::comp16> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 8  9 10 11 12 13 14 15
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);  // 0 1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_comp16);  // 8 9 10 11 12 13 14 15
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair transition<Layout::any2, Layout::merge4> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  4  5  8  9 12 13
        // right : 1  3  5  7  9 11 13 15 -> 3  2  7  6 11 10 15 14
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_2);  // 3  1  7  5 11  9 15 13
        __m256 swapped_left   = _mm256_blend_ps(left, reversed_right, 0b10101010);        // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_blend_ps(left, reversed_right, 0b01010101);        // 3  2  7  6 11 10 15 14
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair transition<Layout::merge4, Layout::any2> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 3  2  7  6 11 10 15 14 -> 1  3  5  7  9 11 13 15
        __m256 swapped_left   = _mm256_blend_ps(left, right, 0b10101010);                         // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_blend_ps(left, right, 0b01010101);                         // 3  1  7  5 11  9 15 13
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_2);  // 1  3  5  7  9 11 13 15
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair transition<Layout::any2, Layout::merge8> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 -> 0  1  2  3  8  9 10 11
        // right : 1  3  5  7  9 11 13 15 -> 7  6  5  4 15 14 13 12
        __m256 swapped_left   = _mm256_unpacklo_ps(left, right);                                  // 0  1  2  3  8  9 10 11
        __m256 swapped_right  = _mm256_unpackhi_ps(left, right);                                  // 4  5  6  7 12 13 14 15
        __m256 reversed_right = _mm256_permutevar8x32_ps(swapped_right, permutations.reverse_4);  // 7  6  5  4 15 14 13 12
        return {swapped_left, reversed_right};
    }

    template<> inline __m256_pair transition<Layout::merge8, Layout::comp4> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 7  6  5  4 15 14 13 12 -> 2  3  6  7 10 11 14 15
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_4);  // 4  5  6  7 12 13 14 15
        __m256 swapped_left   = _mm256_shuffle_ps(left, reversed_right, 0b01000100);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, reversed_right, 0b11101110);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair transition<Layout::comp4, Layout::any2> (__m256 left, __m256 right, const AVXSortPermutations&) {
        // left  : 0  1  4  5  8  9 12 13 -> 0  2  4  6  8 10 12 14
        // right : 2  3  6  7 10 11 14 15 -> 1  3  5  7  9 11 13 15
        __m256 unpacked_left  = _mm256_unpacklo_ps(left, right);                               // 0  2  1  3  8 10  9 11
        __m256 unpacked_right = _mm256_unpackhi_ps(left, right);                               // 4  6  5  7 12 14 13 15
        __m256 swapped_left   = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b01000100);  // 0  2  4  6  8 10 12 14
        __m256 swapped_right  = _mm256_shuffle_ps(unpacked_left, unpacked_right, 0b11101110);  // 1  3  5  7  9 11 13 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair transition<Layout::any2, Layout::merge16> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  : 0  2  4  6  8 10 12 14 ->  0  1  2  3  4  5  6  7
        // right : 1  3  5  7  9 11 13 15 -> 15 14 13 12 11 10  9  8
        __m256 swapped_left  = _mm256_permute2f128_ps(left, right, 0b00100000);  // 0  2  4  6  1  3  5  7
        __m256 swapped_right = _mm256_permute2f128_ps(left, right, 0b00110001);  // 8 10 12 14  9 11 13 15

        __m256 permuted_left  = _mm256_permutevar8x32_ps(swapped_left,  permutations.any2_to_comp16);   //  0  1  2  3  4  5  6  7
        __m256 permuted_right = _mm256_permutevar8x32_ps(swapped_right, permutations.any2_to_merge16);  // 15 14 13 12 11 10  9  8
        return {permuted_left, permuted_right};
    }

    template<> inline __m256_pair transition<Layout::merge16, Layout::comp8> (__m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // left  :  0  1  2  3  4  5  6  7 -> 0  1  2  3  8  9 10 11
        // right : 15 14 13 12 11 10  9  8 -> 4  5  6  7 12 13 14 15
        __m256 reversed_right = _mm256_permutevar8x32_ps(right, permutations.reverse_8);  // 8  9 10 11 12 13 14 15
        __m256 swapped_left  = _mm256_permute2f128_ps(left, reversed_right, 0b00100000);  // 0  1  2  3  8  9 10 11
        __m256 swapped_right = _mm256_permute2f128_ps(left, reversed_right, 0b00110001);  // 4  5  6  7 12 13 14 15
        return {swapped_left, swapped_right};
    }

    template<> inline __m256_pair transition<Layout::comp8, Layout::comp4> (__m256 left, __m256 right, const AVXSortPermutations&) {
        // left  : 0  1  2  3  8  9 10 11 -> 0  1  4  5  8  9 12 13
        // right : 4  5  6  7 12 13 14 15 -> 2  3  6  7 10 11 14 15
        __m256 swapped_left   = _mm256_shuffle_ps(left, right, 0b00010001);      // 0  1  4  5  8  9 12 13
        __m256 swapped_right  = _mm256_shuffle_ps(left, right, 0b10111011);      // 2  3  6  7 10 11 14 15
        return {swapped_left, swapped_right};
    }

    inline __m256_pair level_minmax(__m256 left, __m256 right) {
        return {_mm256_min_ps(left, right), _mm256_max_ps(left, right)};
    }

    // Bitonic sorting network blocks : all inputs and outputs are in any2 layout :
    // left  =  0 2 4 6 8 10 12 14
    // right =  1 3 5 7 9 11 13 15

    inline __m256_pair block2(__m256 left, __m256 right) {
        return level_minmax(left, right);
    }

    inline __m256_pair block4(__m256 input_left, __m256 input_right, const AVXSortPermutations& permutations) {
        const auto [merge_input_left,  merge_input_right]  = transition<Layout::any2, Layout::merge4> (input_left, input_right, permutations);
        const auto [merge_result_left, merge_result_right] = level_minmax(merge_input_left, merge_input_right);
        const auto [comp2_input_left,  comp2_input_right]  = transition<Layout::merge4, Layout::any2> (merge_result_left, merge_result_right, permutations);
        return level_minmax(comp2_input_left, comp2_input_right);
    }

    inline __m256_pair block8(__m256 input_left, __m256 input_right, const AVXSortPermutations& permutations) {
        const auto [merge_input_left,  merge_input_right]  = transition<Layout::any2, Layout::merge8> (input_left, input_right, permutations);
        const auto [merge_result_left, merge_result_right] = level_minmax(merge_input_left, merge_input_right);
        const auto [comp4_input_left,  comp4_input_right]  = transition<Layout::merge8, Layout::comp4> (merge_result_left, merge_result_right, permutations);
        const auto [comp4_result_left, comp4_result_right] = level_minmax(comp4_input_left, comp4_input_right);
        const auto [comp2_input_left,  comp2_input_right]  = transition<Layout::comp4, Layout::any2> (comp4_result_left, comp4_result_right, permutations);
        return level_minmax(comp2_input_left, comp2_input_right);
    }

    inline __m256_pair block16(__m256 input_left, __m256 input_right, const AVXSortPermutations& permutations) {
        const auto [merge_input_left,  merge_input_right]  = transition<Layout::any2, Layout::merge16> (input_left, input_right, permutations);
        const auto [merge_result_left, merge_result_right] = level_minmax(merge_input_left, merge_input_right);
        const auto [comp8_input_left,  comp8_input_right]  = transition<Layout::merge16, Layout::comp8> (merge_result_left, merge_result_right, permutations);
        const auto [comp8_result_left, comp8_result_right] = level_minmax(comp8_input_left, comp8_input_right);
        const auto [comp4_input_left,  comp4_input_right]  = transition<Layout::comp8, Layout::comp4> (comp8_result_left, comp8_result_right, permutations);
        const auto [comp4_result_left, comp4_result_right] = level_minmax(comp4_input_left, comp4_input_right);
        const auto [comp2_input_left,  comp2_input_right]  = transition<Layout::comp4, Layout::any2> (comp4_result_left, comp4_result_right, permutations);
        return level_minmax(comp2_input_left, comp2_input_right);
    }

    // Load the values in the array and transition them to level0 layout
    inline __m256_pair load_array(const std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        // Load as comp16 layout, then transition to the first block's input layout (any2)
        __m256 left  = _mm256_loadu_ps(values.data());      // 0  1  2  3  4  5  6  7
        __m256 right = _mm256_loadu_ps(values.data() + 8);  // 8  9 10 11 12 13 14 15
        return transition<Layout::comp16, Layout::any2>(left, right, permutations);
    }

    inline void store_array(std::array<float, 16>& values, __m256 left, __m256 right, const AVXSortPermutations& permutations) {
        // The results are in any2 layout, convert them back to comp16 and store
        const auto [output_left, output_right] = transition<Layout::any2, Layout::comp16> (left, right, permutations);
        _mm256_storeu_ps(values.data(),     output_left);
        _mm256_storeu_ps(values.data() + 8, output_right);
    }

    inline __m256_pair sort_16(__m256 input_left, __m256 input_right, const AVXSortPermutations& permutations) {
        // Everything here is in any2 layout
        const auto [block2_left,  block2_right]  = block2 (input_left,  input_right);
        const auto [block4_left,  block4_right]  = block4 (block2_left, block2_right, permutations);
        const auto [block8_left,  block8_right]  = block8 (block4_left, block4_right, permutations);
        const auto [block16_left, block16_right] = block16(block8_left, block8_right, permutations);
        return {block16_left, block16_right};
    }

    inline void sort_16(std::array<float, 16>& values, const AVXSortPermutations& permutations) {
        const auto [input_left,  input_right]  = load_array(values, permutations);
        const auto [output_left, output_right] = sort_16(input_left, input_right, permutations);
        store_array(values, output_left, output_right, permutations);
    }
}
