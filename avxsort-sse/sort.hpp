#pragma once

#include <array>

namespace avxsort::sse {
    void sort(std::array<float, 4>& values);
    void sort(std::array<float, 8>& values);
}
