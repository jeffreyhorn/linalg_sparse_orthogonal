#ifndef TEST_CSC_BOUNDS_HELPERS_H
#define TEST_CSC_BOUNDS_HELPERS_H

#include "sparse_alloc_internal.h"
#include "sparse_matrix_internal.h"

static void test_s231_csc_storage_bounds(void) {
#if SPARSE_IDX_BITS == 64
    /* Impossible byte sizes must reject before inspecting these tiny arrays. */
    idx_t ptr[] = {0, 0};
    idx_t row = 0;
    double value = 1.0;
    SparseCsc csc = {.rows = 1, .cols = IDX_MAX, .nnz = 0, .col_ptr = ptr};
    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
    csc.cols = 1;
    csc.rows = IDX_MAX;
    ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
    csc.rows = 1;
    csc.nnz = IDX_MAX;
    csc.row_idx = &row;
    csc.values = &value;
    ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);

    SparseMatrix fake = {0};
    fake.rows = 1;
    fake.cols = IDX_MAX;
    SparseCsc *exported = NULL;
    ASSERT_ERR(sparse_to_csc(&fake, &exported), SPARSE_ERR_ALLOC);
    ASSERT_NULL(exported);
    fake.cols = 1;
    fake.nnz = IDX_MAX;
    ASSERT_ERR(sparse_to_csc(&fake, &exported), SPARSE_ERR_ALLOC);
    ASSERT_NULL(exported);
#else
    /* IDX_MAX+1 elements fit size_t on the maintained 64-bit hosts. The
     * allocation hook stops at the small CSC shell before huge allocation. */
    SparseMatrix fake = {0};
    fake.rows = 1;
    fake.cols = IDX_MAX;
    SparseCsc *exported = NULL;
    sparse_alloc_test_fail_after(0);
    sparse_err_t err = sparse_to_csc(&fake, &exported);
    sparse_alloc_test_reset();
    ASSERT_ERR(err, SPARSE_ERR_ALLOC);
    ASSERT_NULL(exported);
#endif
}

static void test_s231_csc_export_count_guards(void) {
    SparseMatrix *mat = sparse_create(2, 2);
    ASSERT_NOT_NULL(mat);
    if (!mat)
        return;
    ASSERT_ERR(sparse_insert(mat, 0, 0, 2.0), SPARSE_OK);
    SparseCsc *out = NULL;
    mat->nnz = 0;
    ASSERT_ERR(sparse_to_csc(mat, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    mat->nnz = 2;
    ASSERT_ERR(sparse_to_csc(mat, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    mat->nnz = 1;
    mat->col_headers[0]->row = 2;
    ASSERT_ERR(sparse_to_csc(mat, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    mat->col_headers[0]->row = 0;
    ASSERT_ERR(sparse_to_csc(mat, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_EQ(out->nnz, 1);
        ASSERT_EQ(out->col_ptr[2], 1);
        ASSERT_NEAR(out->values[0], 2.0, 0.0);
    }
    sparse_csc_free(out);
    sparse_free(mat);
}

static void test_s231_csc_invalid_pointer_and_rows(void) {
    idx_t ptr[] = {0, 2, 2};
    idx_t rows[] = {0, 1};
    double values[] = {2.0, 3.0};
    SparseCsc csc = {
        .rows = 2, .cols = 2, .nnz = 2, .col_ptr = ptr, .row_idx = rows, .values = values};
    static const idx_t bad_ptr[][3] = {{1, 2, 2}, {0, 2, 1}, {0, 1, 1}, {0, -1, 2}, {0, 3, 2}};
    for (size_t i = 0; i < sizeof(bad_ptr) / sizeof(bad_ptr[0]); i++) {
        memcpy(ptr, bad_ptr[i], sizeof(ptr));
        SparseMatrix *out = NULL;
        ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
        ASSERT_TRUE(memcmp(ptr, bad_ptr[i], sizeof(ptr)) == 0);
    }
    ptr[0] = 0;
    ptr[1] = 2;
    ptr[2] = 2;
    static const idx_t bad_rows[][2] = {{-1, 1}, {0, 2}, {1, 0}, {0, 0}};
    for (size_t i = 0; i < sizeof(bad_rows) / sizeof(bad_rows[0]); i++) {
        memcpy(rows, bad_rows[i], sizeof(rows));
        SparseMatrix *out = NULL;
        ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
        ASSERT_TRUE(memcmp(rows, bad_rows[i], sizeof(rows)) == 0);
    }
    rows[0] = 0;
    rows[1] = 1;
    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_from_csc(&csc, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out)
        ASSERT_NEAR(sparse_get_phys(out, 1, 0), 3.0, 0.0);
    sparse_free(out);
}

static void test_s231_csc_partial_allocation_cleanup(void) {
    SparseMatrix *mat = sparse_create(1, 1);
    ASSERT_NOT_NULL(mat);
    if (!mat)
        return;
    ASSERT_ERR(sparse_insert(mat, 0, 0, 2.0), SPARSE_OK);
    for (long budget = 0; budget < 4; budget++) {
        SparseCsc *out = NULL;
        sparse_alloc_test_fail_after(budget);
        sparse_err_t err = sparse_to_csc(mat, &out);
        sparse_alloc_test_reset();
        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        ASSERT_NULL(out);
        sparse_csc_free(out);
    }
    SparseCsc *out = NULL;
    ASSERT_ERR(sparse_to_csc(mat, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        for (long budget = 0; budget < 6; budget++) {
            SparseMatrix *copy = NULL;
            sparse_alloc_test_fail_after(budget);
            sparse_err_t err = sparse_from_csc(out, &copy);
            sparse_alloc_test_reset();
            ASSERT_ERR(err, SPARSE_ERR_ALLOC);
            ASSERT_NULL(copy);
            sparse_free(copy);
        }
        SparseMatrix *copy = NULL;
        ASSERT_ERR(sparse_from_csc(out, &copy), SPARSE_OK);
        ASSERT_NOT_NULL(copy);
        if (copy)
            ASSERT_NEAR(sparse_get_phys(copy, 0, 0), 2.0, 0.0);
        sparse_free(copy);
    }
    sparse_csc_free(out);
    sparse_free(mat);
}

#endif
