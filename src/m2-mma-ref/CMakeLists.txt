cmake_minimum_required(VERSION 3.21)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(arches_m2_mma_ref LANGUAGES CXX)
endif()

# M2.2: checks for the host reference of the matrix unit (include/mma-ref.hpp).
add_executable(m2-mma-ref-test main.cpp)
target_include_directories(m2-mma-ref-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_compile_features(m2-mma-ref-test PRIVATE cxx_std_20)
# The reference relies on IEEE float semantics; keep contraction explicit like the RR reference.
target_compile_options(m2-mma-ref-test PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
set_target_properties(m2-mma-ref-test PROPERTIES FOLDER "Applications")
if(COMMAND arches_set_output_dirs)
  arches_set_output_dirs(m2-mma-ref-test)
endif()
