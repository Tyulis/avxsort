#pragma once

#include <array>
#include <cstdint>
#include <immintrin.h>

namespace avxsort::avx2 {
    struct AVXSortPermutations {
    public:
        inline AVXSortPermutations() :
        comp16_to_any2 (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_comp16_to_any2.data()))),
        any2_to_comp16 (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_any2_to_comp16.data()))),
        any2_to_merge16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_any2_to_merge16.data()))),
        reverse_2      (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_2.data()))),
        reverse_4      (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_4.data()))),
        reverse_8      (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_8.data()))) {}

        __m256i comp16_to_any2;
        __m256i any2_to_comp16;
        __m256i any2_to_merge16;
        __m256i reverse_2;
        __m256i reverse_4;
        __m256i reverse_8;

    private:
        alignas(16) constexpr static std::array<uint32_t, 8> template_comp16_to_any2  = {0, 2, 4, 6, 1, 3, 5, 7};
        alignas(16) constexpr static std::array<uint32_t, 8> template_any2_to_comp16  = {0, 4, 1, 5, 2, 6, 3, 7};
        alignas(16) constexpr static std::array<uint32_t, 8> template_any2_to_merge16 = {7, 3, 6, 2, 5, 1, 4, 0};  // Apply any2_to_comp16, then reverse
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_2       = {1, 0, 3, 2, 5, 4, 7, 6};
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_4       = {3, 2, 1, 0, 7, 6, 5, 4};
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_8       = {7, 6, 5, 4, 3, 2, 1, 0};
    };

    // Layouts for length 16 :
    enum class Layout {
        any2,    // left  :  0  2  4  6  8 10 12 14  Same for merge and comp
                 // right :  1  3  5  7  9 11 13 15
        merge4,  // left  :  0  1  4  5  8  9 12 13
                 // right :  3  2  7  6 11 10 15 14
        merge8,  // left  :  0  1  2  3  8  9 10 11
                 // right :  7  6  5  4 15 14 13 12
        merge16, // left  :  0  1  2  3  4  5  6  7
                 // right : 15 14 13 12 11 10  9  8
        comp4,   // left  :  0  1  4  5  8  9 12 13
                 // right :  2  3  6  7 10 11 14 15
        comp8,   // left  :  0  1  2  3  8  9 10 11
                 // right :  4  5  6  7 12 13 14 15
        comp16,  // left  :  0  1  2  3  4  5  6  7  Input-output format
                 // right :  8  9 10 11 12 13 14 15
    };

    template <Layout layout> struct __m256_pair {
        __m256 left;
        __m256 right;
    };

    template <Layout layout> struct __m256_quad {
        __m256_pair<layout> pair1;
        __m256_pair<layout> pair2;
    };

}
