# Standalone build of the SchurILU C library (libschurilu) for C, C++ and
# Julia users. Rust builds the same sources through build.rs.
#
#   cmake -S bindings/c -B build/capi -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/capi
#   cmake --install build/capi --prefix /usr/local
cmake_minimum_required(VERSION 3.18)
project(schurilu_c VERSION 0.2.0 LANGUAGES CXX)

option(BUILD_SHARED_LIBS "Build libschurilu as a shared library" ON)
option(SCHURILU_ITSOL "Include ILUTP and ARMS, the ITSOL-derived methods" ON)

# The kernels live in the repository's src/cpp.
set(_default_kernels "${CMAKE_CURRENT_SOURCE_DIR}/../../src/cpp")
set(SCHURILU_KERNEL_DIR "${_default_kernels}" CACHE PATH "Directory with SchurILU's kernel headers")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_library(schurilu src/capi.cpp)
target_compile_features(schurilu PRIVATE cxx_std_17)
target_include_directories(schurilu
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE ${SCHURILU_KERNEL_DIR})
target_compile_definitions(schurilu PRIVATE SCHURILU_KERNEL_VERSION="${PROJECT_VERSION}")
if(SCHURILU_ITSOL)
  target_compile_definitions(schurilu PRIVATE SCHURILU_WITH_ITSOL)
endif()
if(BUILD_SHARED_LIBS)
  target_compile_definitions(schurilu INTERFACE SCHURILU_SHARED)
endif()
set_target_properties(schurilu PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  VERSION ${PROJECT_VERSION}
  SOVERSION 1)
# The same floating-point semantics as the Python extension: no contraction
# of multiply-add, no fast-math reassociation.
if(MSVC)
  target_compile_options(schurilu PRIVATE /fp:precise /O2 /EHsc)
else()
  target_compile_options(schurilu PRIVATE -ffp-contract=off -fno-fast-math)
endif()

include(GNUInstallDirs)
install(TARGETS schurilu EXPORT schuriluTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/schurilu.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT schuriluTargets NAMESPACE schurilu::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/schurilu
  FILE schuriluConfig.cmake)
