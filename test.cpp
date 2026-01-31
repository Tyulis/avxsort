#include <ctime>
#include <random>
#include <iostream>
#include <algorithm>

#include "avxsort-avx2/sort.hpp"

using namespace avxsort::avx2;

inline void print_array(const std::string& title, const std::array<float, 16>& values) {
    std::cout << title << ":\t[";
    for (float val : values)
        std::cout << val << " ";
    std::cout << "]" << std::endl;
}

constexpr static bool DEBUG = false;
inline void print_intermediate(const std::string& title, __m256 left, __m256 right, const AVXSortPermutations& permutations) {
    if constexpr (DEBUG) {
        std::array<float, 16> values;
        store_array(values, left, right, permutations);
        print_array(title, values);
    }
}

inline void print_intermediate_level0(const std::string& title, __m256 left, __m256 right, const AVXSortPermutations&) {
    if constexpr (DEBUG) {
        std::array<float, 16> values;
        _mm256_storeu_ps(values.data(),     left);
        _mm256_storeu_ps(values.data() + 8, right);
        print_array(title, values);
    }
}

std::array<float, 16> generate_array() {
    std::array<float, 16> values;
    if constexpr (DEBUG) {
        for (unsigned index = 0; index < 16; index++)
            values[index] = static_cast<float> (index);
    } else {
        std::random_device device;  // Will be used to obtain a seed for the random number engine
        std::mt19937 generator(device()); // Standard mersenne_twister_engine seeded with rd()
        std::uniform_real_distribution<float> distribution(-10.0, 10.0);
        for (unsigned index = 0; index < 16; index++)
            values[index] = distribution(generator);
    }
    return values;
}

constexpr static size_t dataset_size = 1000000;
std::vector<std::array<float, 16>> generate_dataset() {
    std::vector<std::array<float, 16>> dataset(dataset_size);
    for (size_t row = 0; row < dataset_size; row++)
        dataset[row] = generate_array();
    return dataset;
}

constexpr static bool benchmark = true;

void test() {
    std::array<float, 16> values = generate_array();
    AVXSortPermutations permutations;

    print_array("Input", values);
    sort(values, permutations);
    print_array("Result", values);
}

void benchmark_avx() {
    std::vector<std::array<float, 16>> dataset = generate_dataset();
    std::clock_t start = std::clock();

    AVXSortPermutations permutations;
    for (std::array<float, 16>& values : dataset)
        sort(values, permutations);

    std::clock_t end = std::clock();
    std::random_device device;
    print_array("Sample", dataset[device() % dataset_size]);

    std::cout << "AVX CPU time : " << static_cast<double>(end - start) / CLOCKS_PER_SEC << std::endl;
}

void benchmark_std() {
    std::vector<std::array<float, 16>> dataset = generate_dataset();
    std::clock_t start = std::clock();

    for (std::array<float, 16>& values : dataset)
        std::sort(values.begin(), values.end());

    std::clock_t end = std::clock();
    std::random_device device;
    print_array("Sample", dataset[device() % dataset_size]);

    std::cout << "STD CPU time : " << static_cast<double>(end - start) / CLOCKS_PER_SEC << std::endl;
}

int main() {
    if constexpr (benchmark) {
        benchmark_avx();
        benchmark_std();
    } else {
        test();
    }
    return 0;
}
