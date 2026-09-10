cmake_minimum_required(VERSION 3.24)
project(sparse_activation_index LANGUAGES CXX)

add_library(sai_kernel MODULE native/kernel.cpp)
target_compile_features(sai_kernel PRIVATE cxx_std_20)
set_target_properties(sai_kernel PROPERTIES
    PREFIX ""
    OUTPUT_NAME "_kernel"
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden)

if(MSVC)
    target_compile_options(sai_kernel PRIVATE /W4)
else()
    target_compile_options(sai_kernel PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(MINGW)
    target_link_options(sai_kernel PRIVATE -static)
endif()

install(TARGETS sai_kernel
    LIBRARY DESTINATION sparse_activation_index
    RUNTIME DESTINATION sparse_activation_index)
