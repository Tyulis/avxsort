#include "length4.hpp"
#include "length8.hpp"

namespace avxsort::sse {
    void sort(std::array<float, 4>& values) {
        sort_4(values);
    }

    void sort(std::array<float, 8>& values) {
        sort_8(values);
    }
}
