cmake_minimum_required(VERSION 3.29)
project(avxsort-benchmark VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_CXX_FLAGS "-O3 -msse -mavx -mavx2 -Wall -Wextra -Werror=switch -Werror=implicit-fallthrough -DWITH_COMMENT_TRACE")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # For clangd

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

add_library(avxsort-avx2
	avxsort-avx2/sort.cpp)

add_library(avxsort-sse
	avxsort-sse/sort.cpp)

add_executable(${PROJECT_NAME}
	test.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE
	avxsort-avx2
	avxsort-sse)

target_link_libraries(${PROJECT_NAME} PRIVATE
	avxsort-avx2
	avxsort-sse)
