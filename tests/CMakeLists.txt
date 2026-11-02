add_executable(phase3-tests
  phase3.cpp
  ../src/arches-v2/units/unit-tp.cpp
  ../src/arches-v2/isa/riscv.cpp
  ../src/arches-v2/isa/registers.cpp
)
target_include_directories(phase3-tests PRIVATE
  ../include ../src ../src/arches-v2
)
target_link_libraries(phase3-tests PRIVATE TBB::tbb Threads::Threads)
target_compile_options(phase3-tests PRIVATE
  $<$<CXX_COMPILER_ID:MSVC>:/bigobj>
  $<$<AND:$<PLATFORM_ID:Linux>,$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>>:-march=native>
)
add_test(NAME phase3-hardware COMMAND phase3-tests)
set_tests_properties(phase3-hardware PROPERTIES TIMEOUT 30)

add_executable(phase4-tests phase4.cpp)
target_include_directories(phase4-tests PRIVATE ../include ../src/trax-kernel)
target_link_libraries(phase4-tests PRIVATE Threads::Threads)
add_test(NAME phase4-reference-and-shapes COMMAND phase4-tests)
set_tests_properties(phase4-reference-and-shapes PROPERTIES TIMEOUT 30)
