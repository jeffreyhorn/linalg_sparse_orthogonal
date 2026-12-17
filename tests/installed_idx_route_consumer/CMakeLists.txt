cmake_minimum_required(VERSION 3.14)
project(s231_installed_route C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT IS_ABSOLUTE "${S231_PREFIX}" OR NOT DEFINED S231_VERSION)
    message(FATAL_ERROR "S231_PREFIX (absolute) and S231_VERSION are required")
endif()
# Do not fall back to a user registry, environment prefix, or another package.
set(Sparse_DIR "${S231_PREFIX}/lib/cmake/Sparse" CACHE PATH "Selected package" FORCE)
find_package(Sparse ${S231_VERSION} EXACT REQUIRED CONFIG
    PATHS "${S231_PREFIX}/lib/cmake/Sparse" NO_DEFAULT_PATH)
add_executable(installed_route main.c)
target_link_libraries(installed_route PRIVATE Sparse::sparse_lu_ortho)
