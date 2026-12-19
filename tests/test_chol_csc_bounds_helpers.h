#ifndef TEST_CHOL_CSC_BOUNDS_HELPERS_H
#define TEST_CHOL_CSC_BOUNDS_HELPERS_H

#include "sparse_alloc_internal.h"
#include "sparse_matrix_internal.h"

static void test_s231_chol_storage_bounds(void) {
    CholCsc *out = NULL;
    /* At idx32, pointer length is representable on 64-bit hosts: deliberately
     * fail the small shell. At idx64, byte overflow rejects before the hook. */
    sparse_alloc_test_fail_after(0);
    sparse_err_t err = chol_csc_alloc(IDX_MAX, 1, &out);
    sparse_alloc_test_reset();
    ASSERT_ERR(err, SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
#if SPARSE_IDX_BITS == 64
    ASSERT_ERR(chol_csc_alloc(1, IDX_MAX, &out), SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
    SparseMatrix fake = {0};
    fake.rows = IDX_MAX;
    fake.cols = IDX_MAX;
    sparse_analysis_t analysis = {0};
    analysis.n = IDX_MAX;
    analysis.type = SPARSE_FACTOR_CHOLESKY;
    ASSERT_ERR(chol_csc_from_sparse_with_analysis(&fake, &analysis, &out), SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
#endif
}

static void test_s231_chol_partial_allocation_cleanup(void) {
    for (long budget = 0; budget < 4; budget++) {
        CholCsc *out = NULL;
        sparse_alloc_test_fail_after(budget);
        sparse_err_t err = chol_csc_alloc(2, 2, &out);
        sparse_alloc_test_reset();
        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        ASSERT_NULL(out);
        chol_csc_free(out);
    }
    CholCsc *out = NULL;
    ASSERT_ERR(chol_csc_alloc(2, 2, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    chol_csc_free(out);
}

static void test_s231_chol_growth_failure_atomicity(void) {
    for (long budget = 0; budget < 2; budget++) {
        CholCsc *out = NULL;
        ASSERT_ERR(chol_csc_alloc(2, 2, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (!out)
            return;
        out->nnz = 1;
        out->row_idx[0] = 1;
        out->values[0] = 3.0;
        idx_t *old_rows = out->row_idx;
        double *old_values = out->values;
        sparse_alloc_test_fail_after(budget);
        sparse_err_t err = chol_csc_grow(out, 5);
        sparse_alloc_test_reset();
        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        ASSERT_EQ(out->capacity, 2);
        ASSERT_TRUE(out->row_idx == old_rows);
        ASSERT_TRUE(out->values == old_values);
        ASSERT_EQ(out->row_idx[0], 1);
        ASSERT_NEAR(out->values[0], 3.0, 0.0);
        ASSERT_ERR(chol_csc_grow(out, 5), SPARSE_OK);
        ASSERT_TRUE(out->capacity >= 5);
        ASSERT_EQ(out->row_idx[0], 1);
        ASSERT_NEAR(out->values[0], 3.0, 0.0);
        chol_csc_free(out);
    }
}

static SparseMatrix *s231_make_factor_fixture(void) {
    SparseMatrix *mat = sparse_create(2, 2);
    if (!mat)
        return NULL;
    if (sparse_insert(mat, 0, 0, 4) != SPARSE_OK || sparse_insert(mat, 0, 1, 1) != SPARSE_OK ||
        sparse_insert(mat, 1, 0, 1) != SPARSE_OK || sparse_insert(mat, 1, 1, 3) != SPARSE_OK) {
        sparse_free(mat);
        return NULL;
    }
    return mat;
}

static void test_s231_factor_failure_and_solve_retry(void) {
    sparse_cholesky_opts_t opts = {0};
    opts.backend = SPARSE_CHOL_BACKEND_CSC;
    opts.reorder = SPARSE_REORDER_NONE;
    int selected = -1;
    opts.used_csc_path = &selected;
    long successful_budget = -1;
    for (long budget = 0; budget < 128; budget++) {
        SparseMatrix *mat = s231_make_factor_fixture();
        ASSERT_NOT_NULL(mat);
        if (!mat)
            return;
        sparse_alloc_test_fail_after(budget);
        sparse_err_t err = sparse_cholesky_factor_opts(mat, &opts);
        sparse_alloc_test_reset();
        ASSERT_EQ(selected, 1);
        if (err == SPARSE_OK) {
            successful_budget = budget;
            const double b[2] = {6, 7};
            double x[2] = {-99, -99};
            sparse_alloc_test_fail_after(0);
            err = sparse_cholesky_solve(mat, b, x);
            sparse_alloc_test_reset();
            ASSERT_ERR(err, SPARSE_ERR_ALLOC);
            ASSERT_NEAR(x[0], -99, 0);
            ASSERT_NEAR(x[1], -99, 0);
            ASSERT_ERR(sparse_cholesky_solve(mat, b, x), SPARSE_OK);
            ASSERT_NEAR(x[0], 1, 1e-12);
            ASSERT_NEAR(x[1], 2, 1e-12);
            sparse_free(mat);
            break;
        }
        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        sparse_free(mat);
        /* Reconstruct from input after hard factor failure; no implicit
         * rollback/reuse guarantee is assumed for a partially attempted factor. */
        mat = s231_make_factor_fixture();
        ASSERT_NOT_NULL(mat);
        if (!mat)
            return;
        ASSERT_ERR(sparse_cholesky_factor_opts(mat, &opts), SPARSE_OK);
        const double b[2] = {6, 7};
        double x[2] = {0};
        ASSERT_ERR(sparse_cholesky_solve(mat, b, x), SPARSE_OK);
        ASSERT_NEAR(x[0], 1, 1e-12);
        ASSERT_NEAR(x[1], 2, 1e-12);
        sparse_free(mat);
    }
    ASSERT_TRUE(successful_budget > 0);
    printf("    s231 factor checked-allocation budget before success: %ld\n", successful_budget);
}

#endif
