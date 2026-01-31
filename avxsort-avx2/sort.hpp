#pragma once

#include <array>

namespace avxsort::avx2 {
    void sort(std::array<float, 16>& values);
    void sort(std::array<float, 32>& values);
    void sort(std::array<float, 64>& values);
}
