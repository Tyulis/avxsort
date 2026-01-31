#pragma once

#include <array>

namespace avxsort::sse {
    void sort(std::array<float, 8>& values);
}
