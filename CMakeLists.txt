cmake_minimum_required(VERSION 3.18...3.31)
project(schurilu LANGUAGES NONE)

# Pure Python builds bypass CMake through pyproject.toml.
include(CheckLanguage)
check_language(CXX)
if(NOT CMAKE_CXX_COMPILER)
  message(FATAL_ERROR
    "SchurILU needs a C++17 compiler. Install one (on macOS: xcode-select --install) "
    "or set SCHURILU_PURE_PYTHON=1 to build the pure Python wheel.")
endif()
enable_language(CXX)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

nanobind_add_module(_core STABLE_ABI NB_STATIC NOMINSIZE
  src/cpp/bindings.cpp
  src/cpp/bind_arms.cpp
  src/cpp/bind_block_cg.cpp
  src/cpp/bind_factor.cpp
  src/cpp/bind_eigen.cpp
  src/cpp/bind_krylov.cpp
  src/cpp/bind_block_fgmres.cpp
  src/cpp/bind_operators.cpp
  src/cpp/bind_parallel.cpp
)
target_compile_features(_core PRIVATE cxx_std_17)
target_link_libraries(_core PRIVATE ${CMAKE_DL_LIBS})
# Keep multiply-add contraction explicit in the numerical kernels.
if(MSVC)
  target_compile_options(_core PRIVATE /fp:precise /O2)
else()
  target_compile_options(_core PRIVATE -ffp-contract=off -fno-fast-math)
endif()
install(TARGETS _core LIBRARY DESTINATION schurilu)
install(FILES CMakeLists.txt DESTINATION schurilu/_native_src)
install(DIRECTORY src/cpp DESTINATION schurilu/_native_src/src
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.cpp")
