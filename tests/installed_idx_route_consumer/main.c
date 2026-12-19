/* Standalone installed-public-API proof of the frozen s231-route-v1 cell. */
#include <sparse/sparse_cholesky.h>
#include <sparse/sparse_csr.h>
#include <sparse/sparse_matrix.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition)                                                                         \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            fprintf(stderr, "installed-route: failed line %d: %s\n", __LINE__, #condition);        \
            goto cleanup;                                                                          \
        }                                                                                          \
    } while (0)

int main(int argc, char **argv) {
    static const double a[4][4] = {{6, 1, 0, 2}, {1, 5, -1, 0}, {0, -1, 4, 1}, {2, 0, 1, 7}};
    static const double expected_x[4] = {1, -2, 3, -1};
    static const double expected_b[4] = {2, -12, 13, -2};
    static const idx_t pointers[5] = {0, 3, 6, 9, 12};
    static const idx_t rows[12] = {0, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3};
    static const double values[12] = {6, 1, 2, 1, 5, -1, -1, 4, 1, 2, 1, 7};
    SparseMatrix *loaded = NULL, *working = NULL;
    SparseCsc *csc = NULL;
    int status = EXIT_FAILURE;
    REQUIRE(argc == 3);
    REQUIRE(strcmp(argv[2], "32") == 0 || strcmp(argv[2], "64") == 0);
    size_t requested_bits = strcmp(argv[2], "64") == 0 ? 64u : 32u;
    /* Check the archive before any index-bearing API call. */
    REQUIRE(sizeof(idx_t) * CHAR_BIT == requested_bits);
    REQUIRE(SPARSE_BUILT_IDX_BITS == requested_bits);
    REQUIRE(sparse_idx_bits() == requested_bits);
    const char *backend = getenv("SPARSE_CHOL_DENSE_BACKEND");
    REQUIRE(backend && strcmp(backend, "builtin") == 0);

    REQUIRE(sparse_load_mm(&loaded, argv[1]) == SPARSE_OK);
    REQUIRE(sparse_to_csc(loaded, &csc) == SPARSE_OK);
    REQUIRE(csc && csc->rows == 4 && csc->cols == 4 && csc->nnz == 12);
    REQUIRE(csc->col_ptr && csc->row_idx && csc->values);
    for (size_t i = 0; i < 5; ++i)
        REQUIRE(csc->col_ptr[i] == pointers[i]);
    for (size_t i = 0; i < 12; ++i) {
        REQUIRE(csc->row_idx[i] == rows[i]);
        REQUIRE(isfinite(csc->values[i]) && csc->values[i] == values[i]);
    }
    REQUIRE(sparse_from_csc(csc, &working) == SPARSE_OK);
    REQUIRE(sparse_rows(working) == 4 && sparse_cols(working) == 4 && sparse_nnz(working) == 12);
    for (idx_t i = 0; i < 4; ++i)
        for (idx_t j = 0; j < 4; ++j) {
            double value = sparse_get_phys(working, i, j);
            REQUIRE(isfinite(value) && value == a[i][j]);
        }
    sparse_free(loaded);
    loaded = NULL;
    sparse_csc_free(csc);
    csc = NULL;

    int selected_csc = -1;
    sparse_cholesky_opts_t opts = {0};
    opts.reorder = SPARSE_REORDER_NONE;
    opts.backend = SPARSE_CHOL_BACKEND_CSC;
    opts.used_csc_path = &selected_csc;
    REQUIRE(sparse_cholesky_factor_opts(working, &opts) == SPARSE_OK);
    REQUIRE(selected_csc == 1);
    double b[4], x[4] = {0};
    memcpy(b, expected_b, sizeof(b));
    REQUIRE(sparse_cholesky_solve(working, b, x) == SPARSE_OK);
    REQUIRE(memcmp(b, expected_b, sizeof(b)) == 0);

    /* Mathematical constants, independent of the loaded/converted matrix. */
    long double residual = 0, forward = 0, a_norm = 0, x_norm = 0, b_norm = 0;
    for (size_t i = 0; i < 4; ++i) {
        REQUIRE(isfinite(x[i]));
        x_norm = fmaxl(x_norm, fabsl((long double)x[i]));
        b_norm = fmaxl(b_norm, fabsl((long double)expected_b[i]));
        forward = fmaxl(forward, fabsl((long double)x[i] - expected_x[i]));
        long double ax = 0, row_norm = 0;
        for (size_t j = 0; j < 4; ++j) {
            REQUIRE(isfinite(x[j]));
            ax += (long double)a[i][j] * x[j];
            row_norm += fabsl((long double)a[i][j]);
            REQUIRE(isfinite(ax) && isfinite(row_norm));
        }
        residual = fmaxl(residual, fabsl(ax - expected_b[i]));
        a_norm = fmaxl(a_norm, row_norm);
    }
    long double scale = fmaxl(1, a_norm * x_norm + b_norm);
    REQUIRE(isfinite(scale) && isfinite(residual) && isfinite(forward));
    REQUIRE(forward <= 1e-12L + 1e-10L * 3);
    REQUIRE(residual <= 1e-12L * scale);
    printf("S231_INSTALLED width=%zu header=%d archive=%zu version=%s csc=%d "
           "residual=%.17Le forward=%.17Le backward=%.17Le\n",
           requested_bits, SPARSE_BUILT_IDX_BITS, sparse_idx_bits(), SPARSE_VERSION_STRING,
           selected_csc, residual, forward, residual / scale);
    status = EXIT_SUCCESS;

cleanup:
    sparse_free(loaded);
    sparse_csc_free(csc);
    sparse_free(working);
    return status;
}
