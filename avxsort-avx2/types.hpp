#pragma once

#include <array>
#include <cstdint>
#include <immintrin.h>

namespace avxsort::avx2 {
    struct AVXSortPermutations {
    public:
        inline AVXSortPermutations() :
        comp16_to_any2        (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_comp16_to_any2.data()))),
        any2_to_comp16        (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_any2_to_comp16.data()))),
        any2_to_reverse_comp16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_any2_to_reverse_comp16.data()))),
        reverse_2             (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_2.data()))),
        reverse_4             (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_4.data()))),
        reverse_8             (_mm256_loadu_si256(reinterpret_cast<const __m256i*>(template_reverse_8.data()))) {}

        __m256i comp16_to_any2;
        __m256i any2_to_comp16;
        __m256i any2_to_reverse_comp16;
        __m256i reverse_2;
        __m256i reverse_4;
        __m256i reverse_8;

    private:
        alignas(16) constexpr static std::array<uint32_t, 8> template_comp16_to_any2         = {0, 2, 4, 6, 1, 3, 5, 7};
        alignas(16) constexpr static std::array<uint32_t, 8> template_any2_to_comp16         = {0, 4, 1, 5, 2, 6, 3, 7};
        alignas(16) constexpr static std::array<uint32_t, 8> template_any2_to_reverse_comp16 = {7, 3, 6, 2, 5, 1, 4, 0};  // Apply any2_to_comp16, then reverse
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_2              = {1, 0, 3, 2, 5, 4, 7, 6};
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_4              = {3, 2, 1, 0, 7, 6, 5, 4};
        alignas(16) constexpr static std::array<uint32_t, 8> template_reverse_8              = {7, 6, 5, 4, 3, 2, 1, 0};
    };

    // Layouts for length 16 :
    enum class PairLayout {
        any2,     // left  :  0  2  4  6  8 10 12 14  Same for merge and comp
                  // right :  1  3  5  7  9 11 13 15
        merge4,   // left  :  0  1  4  5  8  9 12 13
                  // right :  3  2  7  6 11 10 15 14
        merge8,   // left  :  0  1  2  3  8  9 10 11
                  // right :  7  6  5  4 15 14 13 12
        merge16,  // left  :  0  1  2  3  4  5  6  7
                  // right : 15 14 13 12 11 10  9  8
        comp4,    // left  :  0  1  4  5  8  9 12 13
                  // right :  2  3  6  7 10 11 14 15
        comp8,    // left  :  0  1  2  3  8  9 10 11
                  // right :  4  5  6  7 12 13 14 15
        direct,   // left  :  0  1  2  3  4  5  6  7  Input-output format
                  // right :  8  9 10 11 12 13 14 15
        reverse,  // left  : 15 14 13 12 11 10  9  8  Reverse of `direct`
                  // right :  7  6  5  4  3  2  1  0
    };

    enum class QuadLayout {
        any2, merge32, direct, reverse,
    };

    template <QuadLayout layout> struct pair_layouts;

    template<> struct pair_layouts<QuadLayout::any2> {
        constexpr static PairLayout pair1 = PairLayout::any2;
        constexpr static PairLayout pair2 = PairLayout::any2;
    };

    template<> struct pair_layouts<QuadLayout::merge32> {
        constexpr static PairLayout pair1 = PairLayout::direct;
        constexpr static PairLayout pair2 = PairLayout::reverse;
    };

    template<> struct pair_layouts<QuadLayout::direct> {
        constexpr static PairLayout pair1 = PairLayout::direct;
        constexpr static PairLayout pair2 = PairLayout::direct;
    };

    template<> struct pair_layouts<QuadLayout::reverse> {
        constexpr static PairLayout pair1 = PairLayout::reverse;
        constexpr static PairLayout pair2 = PairLayout::reverse;
    };

    enum class OctoLayout {
        any2, merge64, direct,
    };

    template <OctoLayout layout> struct quad_layouts;

    template<> struct quad_layouts<OctoLayout::any2> {
        constexpr static QuadLayout quad1 = QuadLayout::any2;
        constexpr static QuadLayout quad2 = QuadLayout::any2;
    };

    template<> struct quad_layouts<OctoLayout::merge64> {
        constexpr static QuadLayout quad1 = QuadLayout::direct;
        constexpr static QuadLayout quad2 = QuadLayout::reverse;
    };

    template<> struct quad_layouts<OctoLayout::direct> {
        constexpr static QuadLayout quad1 = QuadLayout::direct;
        constexpr static QuadLayout quad2 = QuadLayout::direct;
    };

    template <PairLayout layout> struct __m256_pair {
        __m256 left;
        __m256 right;

        template <PairLayout cast_layout>
        explicit operator __m256_pair<cast_layout>() const {
            return {left, right};
        }
    };

    template <QuadLayout layout> struct __m256_quad {
        using layouts = pair_layouts<layout>;

        __m256_pair<layouts::pair1> pair1;
        __m256_pair<layouts::pair2> pair2;

        template <QuadLayout cast_layout>
        explicit operator __m256_quad<cast_layout>() const {
            using cast_pair_layouts = pair_layouts<cast_layout>;
            return {__m256_pair<cast_pair_layouts::pair1>(pair1), __m256_pair<cast_pair_layouts::pair2>(pair2)};
        }
    };

    template <OctoLayout layout> struct __m256_octo {
        using layouts = quad_layouts<layout>;

        __m256_quad<layouts::quad1> quad1;
        __m256_quad<layouts::quad2> quad2;

        template <OctoLayout cast_layout>
        explicit operator __m256_octo<cast_layout>() const {
            using cast_quad_layouts = quad_layouts<cast_layout>;
            return {__m256_quad<cast_quad_layouts::quad1>(quad1), __m256_quad<cast_quad_layouts::quad2>(quad2)};
        }
    };
}
