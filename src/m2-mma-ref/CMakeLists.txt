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

# Cycle-level checks of the matrix unit against a fake memory, built from the simulator's own headers.
add_executable(m2-mma-unit-test unit-test.cpp)
target_include_directories(m2-mma-unit-test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../arches-v2"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../external")
target_compile_features(m2-mma-unit-test PRIVATE cxx_std_20)
target_compile_options(m2-mma-unit-test PRIVATE
  $<$<AND:$<PLATFORM_ID:Linux>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-march=native>
  $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
if(TARGET TBB::tbb)
  target_link_libraries(m2-mma-unit-test PRIVATE TBB::tbb)
endif()
set_target_properties(m2-mma-unit-test PROPERTIES FOLDER "Applications")
if(COMMAND arches_set_output_dirs)
  arches_set_output_dirs(m2-mma-unit-test)
endif()
