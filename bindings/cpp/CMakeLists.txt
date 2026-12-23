# SchurILU's kernels for C++ programs: header-only templates in src/cpp,
# called directly with no interface layer.
#
# The target carries the include directory and the floating-point flags the
# kernels need to reproduce the Python package bit for bit: no multiply-add
# contraction and no fast-math reassociation. Those flags apply to every
# source of the target that links schurilu::kernels; keep the solver code in
# its own target if the rest of the program should be compiled otherwise.
#
#   add_subdirectory(<SchurILU>/bindings/cpp)       # in the source tree, or
#   find_package(schurilu_kernels)                   # after cmake --install
#   target_link_libraries(app PRIVATE schurilu::kernels)
cmake_minimum_required(VERSION 3.18)
project(schurilu_kernels VERSION 0.2.0 LANGUAGES CXX)

set(SCHURILU_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../src/cpp" CACHE PATH
    "Directory with SchurILU's kernel headers")

add_library(schurilu_kernels INTERFACE)
add_library(schurilu::kernels ALIAS schurilu_kernels)
target_compile_features(schurilu_kernels INTERFACE cxx_std_17)
target_include_directories(schurilu_kernels INTERFACE
  $<BUILD_INTERFACE:${SCHURILU_KERNEL_DIR}> $<INSTALL_INTERFACE:include/schurilu>)
target_compile_options(schurilu_kernels INTERFACE
  $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off -fno-fast-math>)

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
  add_executable(ilut_fgmres examples/ilut_fgmres.cpp)
  target_link_libraries(ilut_fgmres PRIVATE schurilu::kernels)
  if(BUILD_TESTING)
    add_executable(fp_flags tests/fp_flags.cpp)
    target_link_libraries(fp_flags PRIVATE schurilu::kernels)
    add_test(NAME fp_flags COMMAND fp_flags)
    add_test(NAME ilut_fgmres COMMAND ilut_fgmres 20)
  endif()
endif()

include(GNUInstallDirs)
# The kernels only; the bind*.{hpp,cpp} files belong to the Python extension.
file(GLOB _kernel_headers "${SCHURILU_KERNEL_DIR}/*.hpp")
list(FILTER _kernel_headers EXCLUDE REGEX "/bind[^/]*$")
install(FILES ${_kernel_headers} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/schurilu)
install(TARGETS schurilu_kernels EXPORT schurilu_kernelsTargets)
install(EXPORT schurilu_kernelsTargets NAMESPACE schurilu::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/schurilu_kernels
  FILE schurilu_kernelsConfig.cmake)
