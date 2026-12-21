cmake_minimum_required(VERSION 3.14)

# Read version from single-source-of-truth VERSION file
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" SPARSE_VERSION_FROM_FILE)
list(GET SPARSE_VERSION_FROM_FILE 0 SPARSE_VERSION_STRING_FILE)
string(STRIP "${SPARSE_VERSION_STRING_FILE}" SPARSE_VERSION_STRING_FILE)

project(linalg_sparse_orthogonal VERSION ${SPARSE_VERSION_STRING_FILE} LANGUAGES C)

# The maintained package surface is static-first. Keep that explicit in the
# configure path so `BUILD_SHARED_LIBS=ON` is not mistaken for an active
# shared-library packaging contract.
if(BUILD_SHARED_LIBS)
    message(FATAL_ERROR
        "BUILD_SHARED_LIBS=ON was requested, but sparse_lu_ortho currently "
        "maintains only the static archive package surface. Shared-library "
        "packaging and dynamic ABI support are deferred until explicit "
        "export/import and symbol visibility policies, a dynamic ABI policy, "
        "Linux SONAME metadata, macOS install-name/RPATH metadata, Windows "
        "DLL/import-library behavior, installed shared consumer proof, and "
        "runtime-loader validation are added."
    )
endif()

# Package-specific link-mode selectors are not implemented. Reject even OFF or
# STATIC values so a misspelled/unsupported option cannot look accepted.
get_cmake_property(_sparse_cache_variables CACHE_VARIABLES)
foreach(_sparse_cache_variable IN LISTS _sparse_cache_variables)
    string(TOUPPER "${_sparse_cache_variable}" _sparse_option_name)
    if(_sparse_option_name MATCHES "^SPARSE_.*SHARED" OR
       _sparse_option_name STREQUAL "SPARSE_LINKAGE" OR
       _sparse_option_name STREQUAL "SPARSE_LINK_MODE" OR
       _sparse_option_name STREQUAL "SPARSE_LIBRARY_TYPE" OR
       _sparse_option_name STREQUAL "SPARSE_LIBRARY_KIND" OR
       (_sparse_option_name STREQUAL "BUILD_SHARED_LIBS" AND
        NOT _sparse_cache_variable STREQUAL "BUILD_SHARED_LIBS"))
        message(FATAL_ERROR
            "${_sparse_cache_variable} is not a supported sparse package "
            "selector. The maintained package is static-only; shared-library "
            "packaging and dynamic ABI support remain deferred."
        )
    endif()
endforeach()

# Keep the build-tree index type under one validated selector. Installed
# consumers receive their package-width contract separately in Sprint 219.
set(SPARSE_IDX_BITS "32" CACHE STRING "Sparse index width (32 or 64 bits)")
set_property(CACHE SPARSE_IDX_BITS PROPERTY STRINGS 32 64)
if(NOT "${SPARSE_IDX_BITS}" MATCHES "^(32|64)$")
    message(FATAL_ERROR "SPARSE_IDX_BITS must be 32 or 64 (got '${SPARSE_IDX_BITS}')")
endif()

# Ambient compiler definitions can disagree with the cache selector and
# silently change the width of individual objects or generated packages.
get_cmake_property(_sparse_all_variables VARIABLES)
foreach(_sparse_variable IN LISTS _sparse_all_variables)
    if(_sparse_variable MATCHES "^CMAKE_C_FLAGS($|_)")
        separate_arguments(_sparse_c_flag_tokens NATIVE_COMMAND "${${_sparse_variable}}")
        list(JOIN _sparse_c_flag_tokens " " _sparse_c_flags_normalized)
        if(_sparse_c_flags_normalized MATCHES "(^| )[-/]D[ ]*SPARSE_IDX_BITS(=| |$)")
            message(FATAL_ERROR
                "Set SPARSE_IDX_BITS with -DSPARSE_IDX_BITS=32 or 64; "
                "do not define it in ${_sparse_variable}"
            )
        endif()
    endif()
endforeach()

# Generate sparse_version.h from template and VERSION file
set(SPARSE_VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
set(SPARSE_VERSION_MINOR ${PROJECT_VERSION_MINOR})
set(SPARSE_VERSION_PATCH ${PROJECT_VERSION_PATCH})
set(SPARSE_VERSION_STRING ${PROJECT_VERSION})
set(SPARSE_BUILT_IDX_BITS ${SPARSE_IDX_BITS})
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/sparse_version.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/sparse_version.h
    @ONLY
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Compiler warnings — Sprint 29 Day 7 gates the gcc/clang-style flags
# on `NOT MSVC` so the Windows CI job (cl.exe) doesn't trip on
# unrecognised `-W*` switches.  MSVC uses its own `/W3` warning level.
if(NOT MSVC)
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wdouble-promotion
        -Wformat=2
        -Wno-unused-parameter
    )
else()
    # MSVC: enable a strong warning level + treat int-precision losses
    # as informational rather than errors (the Makefile path uses
    # -Wconversion which warns on the same things, but MSVC's default
    # mapping is too noisy for an initial pass).
    add_compile_options(/W3)
    # _CRT_SECURE_NO_WARNINGS: silence MSVC's "unsafe" warnings on
    # stdlib functions (fopen, etc.) that the codebase uses portably.
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    # /experimental:c11atomics enables MSVC's <stdatomic.h> implementation.
    # src/sparse_matrix_internal.h uses _Atomic double + atomic_load /
    # atomic_store for the cached_norm field (Sprint 11 inheritance — see
    # the thread-safety comment block at the top of that header).
    # Without this flag MSVC's <vcruntime_c11_stdatomic.h> emits
    # "error C1189: C atomic support is not enabled".  Surfaced by
    # Sprint 29 Days 7-8 when the Windows CI matrix lit up for the first
    # time.  Flag has been stable since VS 2022 17.5; /std:c11 (from
    # CMAKE_C_STANDARD 11) plus this flag is the MSVC-supported route to
    # C11 atomics on Windows.
    add_compile_options(/experimental:c11atomics)
endif()

# Optional sanitizers
# Usage: -DSANITIZE=asan | -DSANITIZE=ubsan | -DSANITIZE=all | -DSANITIZE=ON (same as all)
set(SANITIZE "" CACHE STRING "Sanitizer mode: asan, ubsan, all, or ON")
if(SANITIZE STREQUAL "asan")
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address)
elseif(SANITIZE STREQUAL "ubsan")
    add_compile_options(-fsanitize=undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=undefined)
elseif(SANITIZE STREQUAL "all" OR SANITIZE STREQUAL "ON")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# Library
add_library(sparse_lu_ortho STATIC
    src/sparse_types.c
    src/sparse_matrix.c
    src/sparse_matrix_build_internal.c
    src/sparse_matrix_io.c
    src/sparse_factor_state_internal.c
    src/sparse_alloc_internal.c
    src/sparse_lu.c
    src/sparse_vector.c
    src/sparse_reorder.c
    src/sparse_cholesky.c
    src/sparse_csr.c
    src/sparse_iterative.c
    src/sparse_cg_internal.c
    src/sparse_iterative_block.c
    src/sparse_iterative_minres.c
    src/sparse_iterative_workspace_internal.c
    src/sparse_ilu.c
    src/sparse_qr.c
    src/sparse_qr_householder.c
    src/sparse_dense.c
    src/sparse_bidiag.c
    src/sparse_svd.c
    src/sparse_svd_partial.c
    src/sparse_lu_csr.c
    src/sparse_lu_csr_struct.c
    src/sparse_ldlt.c
    src/sparse_ic.c
    src/sparse_etree.c
    src/sparse_analysis.c
    src/sparse_colamd.c
    src/sparse_chol_csc.c
    src/sparse_chol_csc_supernodal.c
    src/sparse_ldlt_dense.c
    src/sparse_ldlt_csc.c
    src/sparse_ldlt_csc_rowadj.c
    src/sparse_ldlt_csc_supernodal.c
    src/sparse_eigs_workspace_internal.c
    src/sparse_eigs_dense_internal.c
    src/sparse_eigs_selection_internal.c
    src/sparse_eigs_lobpcg.c
    src/sparse_eigs_thick_restart.c
    src/sparse_eigs.c
    src/sparse_graph_core.c
    src/sparse_graph_coarsen.c
    src/sparse_graph_bisect.c
    src/sparse_graph_refine.c
    src/sparse_graph_separator.c
    src/sparse_graph.c
    src/sparse_reorder_nd.c
    src/sparse_reorder_amd_qg.c
)

set_target_properties(sparse_lu_ortho PROPERTIES
    EXPORT_NAME sparse_lu_ortho
    OUTPUT_NAME sparse_lu_ortho
)
target_compile_definitions(sparse_lu_ortho PUBLIC
    $<BUILD_INTERFACE:SPARSE_IDX_BITS=${SPARSE_IDX_BITS}>
    $<INSTALL_INTERFACE:SPARSE_PACKAGE_IDX_BITS=${SPARSE_IDX_BITS}>
)

# Optional OpenMP support for parallel SpMV: cmake -DSPARSE_OPENMP=ON ..
option(SPARSE_OPENMP "Enable OpenMP parallelization for SpMV" OFF)
if(SPARSE_OPENMP)
    find_package(OpenMP REQUIRED)
    target_compile_definitions(sparse_lu_ortho PUBLIC SPARSE_OPENMP)
    target_link_libraries(sparse_lu_ortho PUBLIC OpenMP::OpenMP_C)
endif()

# Optional mutex support: cmake -DSPARSE_MUTEX=ON ..
option(SPARSE_MUTEX "Enable per-matrix mutex for concurrent insert/remove" OFF)
if(SPARSE_MUTEX)
    find_package(Threads REQUIRED)
    target_compile_definitions(sparse_lu_ortho PUBLIC SPARSE_MUTEX)
    target_link_libraries(sparse_lu_ortho PUBLIC Threads::Threads)
endif()

target_include_directories(sparse_lu_ortho
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# Link -lm on platforms that have a separate math library (not MSVC)
if(NOT MSVC)
    target_link_libraries(sparse_lu_ortho PUBLIC m)
endif()

# Runtime-probed optional dense backends use dlopen/dlsym on non-Apple POSIX
# platforms. Apple resolves those from libSystem; Linux and similar may still
# require an explicit libdl link.
if(UNIX AND NOT APPLE)
    if(CMAKE_DL_LIBS)
        target_link_libraries(sparse_lu_ortho PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()

# Tests
enable_testing()

# Helper function to add a test executable
function(add_sparse_test TEST_NAME)
    add_executable(${TEST_NAME} tests/${TEST_NAME}.c)
    target_link_libraries(${TEST_NAME} PRIVATE sparse_lu_ortho)
    target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
    set_tests_properties(${TEST_NAME} PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

# Test executables
add_sparse_test(test_sparse_matrix)
add_sparse_test(test_idx_width)
add_sparse_test(test_idx_width_functional)
set_tests_properties(test_idx_width_functional PROPERTIES TIMEOUT 120)
add_sparse_test(test_sparse_lu)
add_sparse_test(test_sparse_io)
set_tests_properties(test_sparse_io PROPERTIES TIMEOUT 120)
add_sparse_test(test_known_matrices)
add_sparse_test(test_sparse_vector)
add_sparse_test(test_edge_cases)
add_sparse_test(test_integration)
add_sparse_test(test_sparse_arith)
add_sparse_test(test_suitesparse)
add_sparse_test(test_reorder)
add_sparse_test(test_cholesky)
add_sparse_test(test_csr)
set_tests_properties(test_csr PROPERTIES TIMEOUT 120)
add_sparse_test(test_matmul)
add_sparse_test(test_cholmod_pilot_csc)
set_tests_properties(test_matmul PROPERTIES LABELS "matmul;allocation_failure")
add_sparse_test(test_iterative)
add_sparse_test(test_cg_contract)
set_tests_properties(test_iterative PROPERTIES LABELS "iterative;allocation_failure")
set_tests_properties(test_cg_contract PROPERTIES LABELS "iterative;allocation_failure")
add_sparse_test(test_ilu)
add_sparse_test(test_omp)

# test_threads and test_sprint4_integration use a test-only portable helper:
# pthreads on POSIX and Win32 threads on Windows.
find_package(Threads)
if(WIN32)
    add_sparse_test(test_threads)
    add_sparse_test(test_sprint4_integration)
elseif(Threads_FOUND)
    add_sparse_test(test_threads)
    add_sparse_test(test_sprint4_integration)
    target_link_libraries(test_threads PRIVATE Threads::Threads)
    target_link_libraries(test_sprint4_integration PRIVATE Threads::Threads)
endif()

add_sparse_test(test_sprint5_integration)
add_sparse_test(test_qr)
add_sparse_test(test_qr_corpus)
add_sparse_test(test_qr_solve)
add_sparse_test(test_sprint6_integration)
add_sparse_test(test_dense)
add_sparse_test(test_bidiag)
add_sparse_test(test_svd)
add_sparse_test(test_svd_partial_corpus)
add_sparse_test(test_sprint8_integration)
add_sparse_test(test_fuzz)
add_sparse_test(test_lu_csr)
add_sparse_test(test_block_solvers)
add_sparse_test(test_sprint10_integration)
add_sparse_test(test_sprint11_integration)
add_sparse_test(test_ldlt)
add_test(NAME test_ldlt_linked_list_allocation_failure_gate COMMAND test_ldlt)
set_tests_properties(
    test_ldlt_linked_list_allocation_failure_gate
    PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        ENVIRONMENT "SPARSE_TEST_LDLT_ALLOCATION_ONLY=1"
        LABELS "ldlt;linked_list;allocation_failure")
add_sparse_test(test_sprint12_integration)
add_sparse_test(test_ic)
add_sparse_test(test_minres)
add_sparse_test(test_sprint13_integration)
add_sparse_test(test_etree)
set_tests_properties(test_etree PROPERTIES LABELS "etree;symbolic;allocation_failure")
add_sparse_test(test_colamd)
add_sparse_test(test_bicgstab)
add_sparse_test(test_bicgstab_block)
add_sparse_test(test_cross_solver_oracle)
add_sparse_test(test_stagnation)
add_sparse_test(test_chol_csc)
set_tests_properties(test_chol_csc PROPERTIES TIMEOUT 120)
add_sparse_test(test_chol_csc_supernodal)
add_sparse_test(test_ldlt_csc)
add_sparse_test(test_direct_csc_dispatch)
add_sparse_test(test_direct_csc_regression)
add_sparse_test(test_ldlt_backend_dispatch)
add_sparse_test(test_sprint29_integration)
add_sparse_test(test_eigs)
add_sparse_test(test_eigs_thick_restart)
add_sparse_test(test_eigs_lobpcg)
add_sparse_test(test_graph)
add_sparse_test(test_graph_fm_buckets)
add_sparse_test(test_framework_optin)
add_sparse_test(test_reorder_nd)
add_sparse_test(test_reorder_amd_qg)

# Sprint 229 focused CG contract aliases. These intentionally reuse the three
# maintained owner executables so assertion diagnostics retain the public
# entry point and fixture names while CI can discover and execute the bounded
# corpus by label instead of relying on aggregate CTest counts.
add_test(NAME cg_contract_iterative COMMAND test_cg_contract)
add_test(NAME cg_contract_block COMMAND test_block_solvers)
if(TARGET test_threads)
    add_test(NAME cg_contract_threads COMMAND test_threads)
endif()
set_tests_properties(
    cg_contract_iterative
    cg_contract_block
    PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        LABELS "cg_contract;iterative"
        TIMEOUT 120)
if(TEST cg_contract_threads)
    set_tests_properties(
        cg_contract_threads
        PROPERTIES
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            LABELS "cg_contract;threads"
            TIMEOUT 120)
endif()

# Sprint 230 focused MINRES contract aliases. The three owners separate the
# solver oracle/block/allocation corpus, prepared-handle lifecycle, and legacy
# callback/history/stagnation coverage. MINRES does not advertise CG's
# independent concurrent-handle guarantee, so test_threads is intentionally
# absent from this selector.
add_test(NAME minres_contract_core COMMAND test_minres)
add_test(NAME minres_contract_handles COMMAND test_iterative)
add_test(NAME minres_contract_observability COMMAND test_stagnation)
set_tests_properties(
    minres_contract_core
    minres_contract_handles
    minres_contract_observability
    PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        LABELS "minres_contract;iterative"
        TIMEOUT 120)

# Benchmarks (not part of ctest).  Several benches use POSIX-only APIs
# (`clock_gettime(CLOCK_MONOTONIC, ...)`, `<sys/resource.h>` getrusage,
# `<dirent.h>` directory iteration) that don't have direct MSVC
# equivalents.  Gate those on `NOT WIN32` so the Windows CMake build
# only compiles the portable benches.  Full bench runs ship on the
# POSIX side via `make bench` / `make bench-fast` (Makefile path);
# Sprint 29 Day 13 added `bench-fast` for CI bench-step coverage.
add_executable(bench_fillin benchmarks/bench_fillin.c)
target_link_libraries(bench_fillin PRIVATE sparse_lu_ortho)

add_executable(bench_colamd benchmarks/bench_colamd.c)
target_link_libraries(bench_colamd PRIVATE sparse_lu_ortho)

add_executable(bench_reorder benchmarks/bench_reorder.c)
target_link_libraries(bench_reorder PRIVATE sparse_lu_ortho)
target_include_directories(bench_reorder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

if(NOT WIN32)
    add_executable(bench_main benchmarks/bench_main.c)
    target_link_libraries(bench_main PRIVATE sparse_lu_ortho)

    add_executable(bench_scaling benchmarks/bench_scaling.c)
    target_link_libraries(bench_scaling PRIVATE sparse_lu_ortho)

    add_executable(bench_convergence benchmarks/bench_convergence.c)
    target_link_libraries(bench_convergence PRIVATE sparse_lu_ortho)

    add_executable(bench_refactor benchmarks/bench_refactor.c)
    target_link_libraries(bench_refactor PRIVATE sparse_lu_ortho)

    add_executable(bench_bicgstab benchmarks/bench_bicgstab.c)
    target_link_libraries(bench_bicgstab PRIVATE sparse_lu_ortho)

    add_executable(bench_chol_csc benchmarks/bench_chol_csc.c)
    target_link_libraries(bench_chol_csc PRIVATE sparse_lu_ortho)
    target_include_directories(bench_chol_csc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_ldlt_csc benchmarks/bench_ldlt_csc.c)
    target_link_libraries(bench_ldlt_csc PRIVATE sparse_lu_ortho)
    target_include_directories(bench_ldlt_csc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_refactor_csc benchmarks/bench_refactor_csc.c)
    target_link_libraries(bench_refactor_csc PRIVATE sparse_lu_ortho)
    target_include_directories(bench_refactor_csc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_eigs benchmarks/bench_eigs.c)
    target_link_libraries(bench_eigs PRIVATE sparse_lu_ortho)

    add_executable(bench_eigs_reuse benchmarks/bench_eigs_reuse.c)
    target_link_libraries(bench_eigs_reuse PRIVATE sparse_lu_ortho)
    target_include_directories(bench_eigs_reuse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_svd benchmarks/bench_svd.c)
    target_link_libraries(bench_svd PRIVATE sparse_lu_ortho)
    target_include_directories(bench_svd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_amd_qg benchmarks/bench_amd_qg.c)
    target_link_libraries(bench_amd_qg PRIVATE sparse_lu_ortho)
    target_include_directories(bench_amd_qg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_iterative_reuse benchmarks/bench_iterative_reuse.c)
    target_link_libraries(bench_iterative_reuse PRIVATE sparse_lu_ortho)
    target_include_directories(bench_iterative_reuse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_executable(bench_matmul benchmarks/bench_matmul.c)
    target_link_libraries(bench_matmul PRIVATE sparse_lu_ortho)

    add_executable(bench_add benchmarks/bench_add.c)
    target_link_libraries(bench_add PRIVATE sparse_lu_ortho)

    add_executable(bench_svd_lowrank_memory benchmarks/bench_svd_lowrank_memory.c)
    target_link_libraries(bench_svd_lowrank_memory PRIVATE sparse_lu_ortho)
    target_include_directories(bench_svd_lowrank_memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()

# Example programs (not part of ctest)
add_executable(example_ldlt examples/example_ldlt.c)
target_link_libraries(example_ldlt PRIVATE sparse_lu_ortho)

add_executable(example_ic_minres examples/example_ic_minres.c)
target_link_libraries(example_ic_minres PRIVATE sparse_lu_ortho)

add_executable(example_analysis examples/example_analysis.c)
target_link_libraries(example_analysis PRIVATE sparse_lu_ortho)

add_executable(example_basic_solve examples/example_basic_solve.c)
target_link_libraries(example_basic_solve PRIVATE sparse_lu_ortho)

add_executable(example_compressed_input examples/example_compressed_input.c)
target_link_libraries(example_compressed_input PRIVATE sparse_lu_ortho)

add_executable(example_minnorm examples/example_minnorm.c)
target_link_libraries(example_minnorm PRIVATE sparse_lu_ortho)

add_executable(example_colamd examples/example_colamd.c)
target_link_libraries(example_colamd PRIVATE sparse_lu_ortho)

add_executable(example_condition examples/example_condition.c)
target_link_libraries(example_condition PRIVATE sparse_lu_ortho)

add_executable(example_eigs examples/example_eigs.c)
target_link_libraries(example_eigs PRIVATE sparse_lu_ortho)

add_executable(example_iterative examples/example_iterative.c)
target_link_libraries(example_iterative PRIVATE sparse_lu_ortho)

add_executable(example_least_squares examples/example_least_squares.c)
target_link_libraries(example_least_squares PRIVATE sparse_lu_ortho)

add_executable(example_matrix_free examples/example_matrix_free.c)
target_link_libraries(example_matrix_free PRIVATE sparse_lu_ortho)

add_executable(example_matrix_market examples/example_matrix_market.c)
target_link_libraries(example_matrix_market PRIVATE sparse_lu_ortho)

add_executable(example_svd_lowrank examples/example_svd_lowrank.c)
target_link_libraries(example_svd_lowrank PRIVATE sparse_lu_ortho)

# ─── Installation ────────────────────────────────────────────────────

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Adjust include path for installed headers (under sparse/ subdirectory)
target_include_directories(sparse_lu_ortho
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

install(TARGETS sparse_lu_ortho
    EXPORT SparseTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/sparse
    FILES_MATCHING PATTERN "*.h"
    PATTERN "*.h.in" EXCLUDE
    PATTERN "sparse_version.h" EXCLUDE
)

# Install generated version header
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/sparse_version.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/sparse
)

# CMake package config files
set(SPARSE_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/Sparse)

install(EXPORT SparseTargets
    FILE SparseTargets.cmake
    NAMESPACE Sparse::
    DESTINATION ${SPARSE_CMAKE_DIR}
)

configure_package_config_file(
    cmake/SparseConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/SparseConfig.cmake
    INSTALL_DESTINATION ${SPARSE_CMAKE_DIR}
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/SparseConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    # The maintained package story is static-first and does not claim a broad
    # dynamic-ABI guarantee. Keep CMake package-version compatibility exact so
    # the generated version file does not overstate that contract.
    COMPATIBILITY ExactVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/SparseConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/SparseConfigVersion.cmake
    DESTINATION ${SPARSE_CMAKE_DIR}
)

# pkg-config metadata for the maintained static archive package surface.
# Keep generated flags aligned with sparse.pc.in and semantic install tests.
set(PREFIX ${CMAKE_INSTALL_PREFIX})
set(VERSION ${PROJECT_VERSION})
set(SPARSE_PACKAGE_IDX_BITS ${SPARSE_IDX_BITS})
set(SPARSE_PC_LIBS_EXTRA "")
if(SPARSE_MUTEX)
    string(APPEND SPARSE_PC_LIBS_EXTRA " -pthread")
endif()
if(SPARSE_OPENMP)
    string(APPEND SPARSE_PC_LIBS_EXTRA " ${OpenMP_C_FLAGS}")
endif()
configure_file(sparse.pc.in ${CMAKE_CURRENT_BINARY_DIR}/sparse.pc @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/sparse.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
