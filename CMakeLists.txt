cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES NONE)

# The compiled kernels are optional: when they cannot be built (no C++
# compiler, Python older than 3.10, or SCHURILU_PURE_PYTHON=ON) the package is
# installed as pure Python and uses its reference implementation.
option(SCHURILU_PURE_PYTHON "Skip the compiled extension" OFF)
if(DEFINED ENV{SCHURILU_PURE_PYTHON} AND "$ENV{SCHURILU_PURE_PYTHON}")
  set(SCHURILU_PURE_PYTHON ON)
endif()
if(SCHURILU_PURE_PYTHON)
  message(STATUS "schurilu: building without the compiled extension")
  return()
endif()

include(CheckLanguage)
check_language(CXX)
if(NOT CMAKE_CXX_COMPILER)
  message(WARNING "schurilu: no C++ compiler found, installing pure Python")
  return()
endif()
enable_language(CXX)

find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
if(Python_VERSION VERSION_LESS 3.10)
  message(WARNING "schurilu: compiled kernels need Python >= 3.10, installing pure Python")
  return()
endif()
find_package(nanobind CONFIG QUIET)
if(NOT nanobind_FOUND)
  message(WARNING "schurilu: nanobind not found, installing pure Python")
  return()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

nanobind_add_module(_core STABLE_ABI NB_STATIC NOMINSIZE
  src/cpp/bindings.cpp
  src/cpp/bind_arms.cpp
  src/cpp/bind_factor.cpp
  src/cpp/bind_krylov.cpp
  src/cpp/bind_operators.cpp
)
target_compile_features(_core PRIVATE cxx_std_17)
# Keep floating-point evaluation identical to the Python reference: no FMA
# contraction, no fast-math.
if(MSVC)
  target_compile_options(_core PRIVATE /fp:precise /O2)
else()
  target_compile_options(_core PRIVATE -ffp-contract=off -fno-fast-math)
endif()
install(TARGETS _core LIBRARY DESTINATION schurilu)
