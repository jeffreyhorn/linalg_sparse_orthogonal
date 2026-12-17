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

if(S231_INSPECT_ABI)
    include(CheckTypeSize)
    check_type_size("long" S231_SIZEOF_LONG LANGUAGE C)
    check_type_size("size_t" S231_SIZEOF_SIZE_T LANGUAGE C)
endif()

# Negative-test hook: retain the selected headers/width while linking a foreign
# archive, so the public runtime guard must reject it before any index use.
if(DEFINED S231_ARCHIVE_OVERRIDE)
    set_property(TARGET Sparse::sparse_lu_ortho PROPERTY IMPORTED_LOCATION "${S231_ARCHIVE_OVERRIDE}")
    foreach(config NOCONFIG DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_property(TARGET Sparse::sparse_lu_ortho PROPERTY IMPORTED_LOCATION_${config}
            "${S231_ARCHIVE_OVERRIDE}")
    endforeach()
endif()

add_executable(installed_route main.c)
target_link_libraries(installed_route PRIVATE Sparse::sparse_lu_ortho)
