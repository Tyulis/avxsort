#include <ctime>
#include <random>
#include <iostream>
#include <algorithm>

#include "avxsort-avx2/sort.hpp"
#include "avxsort-sse/sort.hpp"

constexpr static bool DEBUG = false;
constexpr static bool BENCHMARK = true;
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
        std::random_device device;  // Will be used to obtain a seed for the random number engine
        std::mt19937 generator(device()); // Standard mersenne_twister_engine seeded with rd()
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
    std::array<float, length> values = generate_array<length>();

    print_array("Input", values);

    if constexpr (length <= 8)
        avxsort::sse::sort(values);
    else
        avxsort::avx2::sort(values);

    print_array("Result", values);

    float last_value = values[0];
    for (auto it = values.begin() + 1; it != values.end(); it++) {
        if (*it < last_value)
            std::cerr << "ERROR : values[" << it - values.begin() << "] = " << *it << " < values[" << (it - values.begin()) - 1 << "] = " << last_value << std::endl;
        last_value = *it;
    }
}

template <size_t length> void benchmark_sse(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        avxsort::sse::sort(values);

    std::clock_t end = std::clock();
    std::random_device device;
    print_array("Sample", dataset[device() % DATASET_SIZE]);

    std::cout << "SSE CPU time, length " << length << " : " << static_cast<double>(end - start) / CLOCKS_PER_SEC << std::endl;
}

template <size_t length> void benchmark_avx(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        avxsort::avx2::sort(values);

    std::clock_t end = std::clock();
    std::random_device device;
    print_array("Sample", dataset[device() % DATASET_SIZE]);

    std::cout << "AVX CPU time, length " << length << " : " << static_cast<double>(end - start) / CLOCKS_PER_SEC << std::endl;
}

template <size_t length> void benchmark_std(std::vector<std::array<float, length>> dataset) {
    std::clock_t start = std::clock();

    for (std::array<float, length>& values : dataset)
        std::sort(values.begin(), values.end());

    std::clock_t end = std::clock();
    std::random_device device;
    print_array("Sample", dataset[device() % DATASET_SIZE]);

    std::cout << "STD CPU time, length " << length << " : " << static_cast<double>(end - start) / CLOCKS_PER_SEC << std::endl;
}

template <size_t length> void benchmark() {
    std::vector<std::array<float, length>> dataset = generate_dataset<length, DATASET_SIZE>();
    if constexpr (length <= 8)
        benchmark_sse<length>(dataset);
    else
        benchmark_avx<length>(dataset);

    benchmark_std<length>(dataset);
}

int main() {
    if constexpr (BENCHMARK) {
        benchmark<4>();
        benchmark<8>();
        benchmark<16>();
        benchmark<32>();
        benchmark<64>();
    } else {
        test<4>();
        test<8>();
        test<16>();
        test<32>();
        test<64>();
    }
    return 0;
}
