#include "length8.hpp"

namespace avxsort::sse {
    void sort(std::array<float, 8>& values) {
        sort_8(values);
    }
}
