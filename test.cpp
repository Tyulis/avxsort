#include <ctime>
#include <random>
#include <string>
#include <iostream>
#include <algorithm>
#include <unordered_set>

#include "avxsort-avx2/sort.hpp"
#include "avxsort-sse/sort.hpp"

constexpr static bool DEBUG = false;
constexpr static size_t NOF_TESTS = 100;
constexpr static size_t DATASET_SIZE = 1000000;

template <size_t length>
inline void print_array(const std::string& title, const std::array<float, length>& values) {
    std::cout << title << ":\t[";
    for (float val : values)
        std::cout << val << " ";
    std::cout << "]" << std::endl;
}

template <size_t length>
std::array<float, length> generate_array() {
    std::array<float, length> values;
    if constexpr (DEBUG) {
        for (unsigned index = 0; index < length; index++)
            values[index] = static_cast<float> (index);
    } else {
        std::random_device device;
        std::mt19937 generator(device());
        std::uniform_real_distribution<float> distribution(-10.0, 10.0);
        for (unsigned index = 0; index < length; index++)
            values[index] = distribution(generator);
    }
    return values;
}

template <size_t length, size_t dataset_size>
std::vector<std::array<float, length>> generate_dataset() {
    std::vector<std::array<float, length>> dataset(dataset_size);
    for (size_t row = 0; row < dataset_size; row++)
        dataset[row] = generate_array<length> ();
    return dataset;
}

template <size_t length> void test() {
    std::cout << "TEST length " << length;

    bool has_errors = false;
    for (size_t test_index = 0; test_index < NOF_TESTS; test_index++) {
        std::array<float, length> values = generate_array<length>();

        if constexpr (length <= 8)
            avxsort::sse::sort(values);
        else
            avxsort::avx2::sort(values);

        bool has_errors = false;
        float last_value = values[0];
        for (auto it = values.begin() + 1; it != values.end(); it++) {
            if (*it < last_value) {
                std::cout << std::endl << "ERROR : values[" << it - values.begin() << "] = " << *it << " < values[" << (it - values.begin()) - 1 << "] = " << last_value;
                has_errors = true;
            }
            last_value = *it;
        }

        if (has_errors) {
            std::cout << std::endl;
            print_array("For the previous errors : input ", values);
            print_array("For the previous errors : result", values);
            break;
        }
    }

    if (!has_errors)
        std::cout << " OK" << std::endl;
}

template <size_t length> double benchmark_sse(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        avxsort::sse::sort(values);

    std::clock_t end = std::clock();

    double duration = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    std::cout << "SSE CPU time, " << DATASET_SIZE << " arrays of length " << length << " : " << duration << std::endl;
    return duration;
}

template <size_t length> double benchmark_avx(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        avxsort::avx2::sort(values);

    std::clock_t end = std::clock();

    double duration = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    std::cout << "AVX CPU time, " << DATASET_SIZE << " arrays of length " << length << " : " << duration << std::endl;
    return duration;
}

template <size_t length> double benchmark_std(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        std::sort(values.begin(), values.end());

    std::clock_t end = std::clock();

    double duration = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    std::cout << "STD CPU time, " << DATASET_SIZE << " arrays of length " << length << " : " << duration << std::endl;
    return duration;
}

template <size_t length> void benchmark() {
    std::vector<std::array<float, length>> dataset = generate_dataset<length, DATASET_SIZE>();
    double simd_duration;
    if constexpr (length <= 8)
        simd_duration = benchmark_sse<length>(dataset);
    else
        simd_duration = benchmark_avx<length>(dataset);

    double stdlib_duration = benchmark_std<length>(dataset);

    std::cout << "For length " << length << ", SIMD is " << stdlib_duration / simd_duration << " times faster than std::sort" << std::endl;
}

int main(int argc, char** argv) {
    std::unordered_set<std::string> args(argv, argv + argc);

    if (args.contains("-b")) {
        benchmark<4>();
        benchmark<8>();
        benchmark<16>();
        benchmark<32>();
        benchmark<64>();
    } else if (args.contains("-t")) {
        test<4>();
        test<8>();
        test<16>();
        test<32>();
        test<64>();
    } else {
        std::cerr << "Usage : " << argv[0] << " [-b|-t]" << std::endl;
        std::cerr << "   -b : Run a benchmark against the standard library std::sort function" << std::endl;
        std::cerr << "   -t : Run some tests on the SIMD kernels" << std::endl;
    }
    return 0;
}
