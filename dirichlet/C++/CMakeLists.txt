cmake_minimum_required(VERSION 3.16)
project(qtflow_dirichlet_legendre_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

add_library(qtflow_core
    src/qtflow_core.cpp
)

target_include_directories(qtflow_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(qtflow_core
    PUBLIC
        Eigen3::Eigen
        PkgConfig::FFTW3
)

add_executable(qtflow_smoke examples/qtflow_smoke.cpp)
target_link_libraries(qtflow_smoke PRIVATE qtflow_core)

add_executable(qtflow_export_state examples/qtflow_export_state.cpp)
target_link_libraries(qtflow_export_state PRIVATE qtflow_core)
