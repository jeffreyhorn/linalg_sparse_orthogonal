#include "sparse_cholesky.h"
#include "sparse_csr.h"
#include "sparse_lu.h"
#include "sparse_matrix.h"
#include "sparse_types.h"
#include "test_framework.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef DATA_DIR
#define DATA_DIR "tests/data"
#endif
#define SS_DIR DATA_DIR "/suitesparse"

#include "test_csc_bounds_helpers.h"
#include "test_idx_route_oracle_helpers.h"

/* ═══════════════════════════════════════════════════════════════════════
 * CSR tests
 * ═══════════════════════════════════════════════════════════════════════ */

/* Known 3x3 → verify CSR arrays */
static void test_csr_known(void) {
    SparseMatrix *A = sparse_create(3, 3);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 2, 3.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 2, 0, 7.0);
    sparse_insert(A, 2, 2, 9.0);

    SparseCsr *csr = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr), SPARSE_OK);
    ASSERT_NOT_NULL(csr);

    ASSERT_EQ(csr->rows, 3);
    ASSERT_EQ(csr->cols, 3);
    ASSERT_EQ(csr->nnz, 5);

    /* row_ptr: [0, 2, 3, 5] */
    ASSERT_EQ(csr->row_ptr[0], 0);
    ASSERT_EQ(csr->row_ptr[1], 2);
    ASSERT_EQ(csr->row_ptr[2], 3);
    ASSERT_EQ(csr->row_ptr[3], 5);

    /* Row 0: cols 0, 2 */
    ASSERT_EQ(csr->col_idx[0], 0);
    ASSERT_NEAR(csr->values[0], 1.0, 0.0);
    ASSERT_EQ(csr->col_idx[1], 2);
    ASSERT_NEAR(csr->values[1], 3.0, 0.0);

    /* Row 1: col 1 */
    ASSERT_EQ(csr->col_idx[2], 1);
    ASSERT_NEAR(csr->values[2], 5.0, 0.0);

    /* Row 2: cols 0, 2 */
    ASSERT_EQ(csr->col_idx[3], 0);
    ASSERT_NEAR(csr->values[3], 7.0, 0.0);
    ASSERT_EQ(csr->col_idx[4], 2);
    ASSERT_NEAR(csr->values[4], 9.0, 0.0);

    sparse_csr_free(csr);
    sparse_free(A);
}

/* Round-trip: matrix → CSR → matrix → verify entries */
static void test_csr_roundtrip(void) {
    SparseMatrix *A = sparse_create(4, 3);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 2, 2.0);
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 2, 0, 4.0);
    sparse_insert(A, 2, 1, 5.0);
    sparse_insert(A, 3, 2, 6.0);

    SparseCsr *csr = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr), SPARSE_OK);

    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csr(csr, &B), SPARSE_OK);
    ASSERT_NOT_NULL(B);

    ASSERT_EQ(sparse_rows(B), 4);
    ASSERT_EQ(sparse_cols(B), 3);
    ASSERT_EQ(sparse_nnz(B), 6);

    ASSERT_NEAR(sparse_get_phys(B, 0, 0), 1.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 0, 2), 2.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 1, 1), 3.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 2, 0), 4.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 2, 1), 5.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 3, 2), 6.0, 0.0);

    sparse_csr_free(csr);
    sparse_free(A);
    sparse_free(B);
}

/* Empty matrix → CSR with nnz=0 */
static void test_csr_empty(void) {
    SparseMatrix *A = sparse_create(3, 3);

    SparseCsr *csr = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr), SPARSE_OK);
    ASSERT_NOT_NULL(csr);
    ASSERT_EQ(csr->nnz, 0);
    ASSERT_EQ(csr->row_ptr[0], 0);
    ASSERT_EQ(csr->row_ptr[3], 0);

    /* Round-trip */
    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csr(csr, &B), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(B), 0);

    sparse_csr_free(csr);
    sparse_free(A);
    sparse_free(B);
}

/* Dense 2x2 → all entries present */
static void test_csr_dense(void) {
    SparseMatrix *A = sparse_create(2, 2);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 1, 2.0);
    sparse_insert(A, 1, 0, 3.0);
    sparse_insert(A, 1, 1, 4.0);

    SparseCsr *csr = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr), SPARSE_OK);
    ASSERT_EQ(csr->nnz, 4);

    /* Round-trip */
    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csr(csr, &B), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(B), 4);
    ASSERT_NEAR(sparse_get_phys(B, 0, 0), 1.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 0, 1), 2.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 1, 0), 3.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 1, 1), 4.0, 0.0);

    sparse_csr_free(csr);
    sparse_free(A);
    sparse_free(B);
}

/* Public compressed-first constructor from CSR */
static void test_create_from_csr_entry_path(void) {
    idx_t row_ptr[] = {0, 2, 3, 5};
    idx_t col_idx[] = {0, 2, 1, 0, 2};
    double values[] = {1.0, 3.0, 5.0, 7.0, 9.0};
    SparseCsr csr = {
        .rows = 3,
        .cols = 3,
        .nnz = 5,
        .row_ptr = row_ptr,
        .col_idx = col_idx,
        .values = values,
    };

    SparseMatrix *A = sparse_create_from_csr(&csr);
    ASSERT_NOT_NULL(A);
    ASSERT_EQ(sparse_rows(A), 3);
    ASSERT_EQ(sparse_cols(A), 3);
    ASSERT_EQ(sparse_nnz(A), 5);
    ASSERT_NEAR(sparse_get_phys(A, 0, 0), 1.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 0, 2), 3.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 1, 1), 5.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 2, 0), 7.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 2, 2), 9.0, 0.0);

    sparse_free(A);
}

static void test_csr_diagnostic_constructor_rejects_bad_inputs(void) {
    idx_t row_ptr_good[] = {0, 1};
    idx_t col_idx_good[] = {0};
    double values_good[] = {2.0};
    SparseCsr good = {
        .rows = 1,
        .cols = 1,
        .nnz = 1,
        .row_ptr = row_ptr_good,
        .col_idx = col_idx_good,
        .values = values_good,
    };
    SparseMatrix *mat = NULL;

    ASSERT_ERR(sparse_from_csr(NULL, &mat), SPARSE_ERR_NULL);
    ASSERT_NULL(mat);
    ASSERT_ERR(sparse_from_csr(&good, NULL), SPARSE_ERR_NULL);

    SparseCsr bad_shape = good;
    bad_shape.rows = -1;
    ASSERT_ERR(sparse_from_csr(&bad_shape, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);
    ASSERT_NULL(sparse_create_from_csr(&bad_shape));

    SparseCsr bad_nnz = good;
    bad_nnz.nnz = -1;
    ASSERT_ERR(sparse_from_csr(&bad_nnz, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    SparseCsr missing_row_ptr = good;
    missing_row_ptr.row_ptr = NULL;
    ASSERT_ERR(sparse_from_csr(&missing_row_ptr, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    SparseCsr missing_col_idx = good;
    missing_col_idx.col_idx = NULL;
    ASSERT_ERR(sparse_from_csr(&missing_col_idx, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_ptr_nonzero_start[] = {1, 1};
    SparseCsr bad_start = good;
    bad_start.row_ptr = row_ptr_nonzero_start;
    ASSERT_ERR(sparse_from_csr(&bad_start, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_ptr_nonmonotonic[] = {0, 2, 1};
    SparseCsr bad_monotonic = good;
    bad_monotonic.rows = 2;
    bad_monotonic.nnz = 1;
    bad_monotonic.row_ptr = row_ptr_nonmonotonic;
    ASSERT_ERR(sparse_from_csr(&bad_monotonic, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_ptr_bad_end[] = {0, 0};
    SparseCsr bad_end = good;
    bad_end.row_ptr = row_ptr_bad_end;
    ASSERT_ERR(sparse_from_csr(&bad_end, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_idx_oob[] = {1};
    SparseCsr bad_index = good;
    bad_index.col_idx = col_idx_oob;
    ASSERT_ERR(sparse_from_csr(&bad_index, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_ptr_two[] = {0, 2};
    idx_t col_idx_duplicate[] = {0, 0};
    double values_two[] = {1.0, 2.0};
    SparseCsr bad_duplicate = {
        .rows = 1,
        .cols = 2,
        .nnz = 2,
        .row_ptr = row_ptr_two,
        .col_idx = col_idx_duplicate,
        .values = values_two,
    };
    ASSERT_ERR(sparse_from_csr(&bad_duplicate, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_idx_unsorted[] = {1, 0};
    SparseCsr bad_unsorted = bad_duplicate;
    bad_unsorted.col_idx = col_idx_unsorted;
    ASSERT_ERR(sparse_from_csr(&bad_unsorted, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);
}

static void test_csr_constructor_copies_caller_owned_arrays(void) {
    idx_t row_ptr[] = {0, 2};
    idx_t col_idx[] = {0, 1};
    double values[] = {4.0, -1.0};
    SparseCsr csr = {
        .rows = 1,
        .cols = 2,
        .nnz = 2,
        .row_ptr = row_ptr,
        .col_idx = col_idx,
        .values = values,
    };

    SparseMatrix *A = NULL;
    ASSERT_ERR(sparse_from_csr(&csr, &A), SPARSE_OK);
    ASSERT_NOT_NULL(A);

    col_idx[0] = 1;
    values[0] = 99.0;
    ASSERT_NEAR(sparse_get_phys(A, 0, 0), 4.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 0, 1), -1.0, 0.0);

    sparse_free(A);
}

/* NULL inputs → proper error codes */
static void test_csr_null(void) {
    SparseCsr *csr;
    SparseMatrix *mat;
    ASSERT_ERR(sparse_to_csr(NULL, &csr), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_from_csr(NULL, &mat), SPARSE_ERR_NULL);
    ASSERT_NULL(sparse_create_from_csr(NULL));

    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_ERR(sparse_to_csr(A, NULL), SPARSE_ERR_NULL);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * CSC tests
 * ═══════════════════════════════════════════════════════════════════════ */

/* Known 3x3 → verify CSC arrays */
static void test_csc_known(void) {
    SparseMatrix *A = sparse_create(3, 3);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 2, 3.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 2, 0, 7.0);
    sparse_insert(A, 2, 2, 9.0);

    SparseCsc *csc = NULL;
    ASSERT_ERR(sparse_to_csc(A, &csc), SPARSE_OK);
    ASSERT_NOT_NULL(csc);

    ASSERT_EQ(csc->nnz, 5);

    /* col_ptr: [0, 2, 3, 5] */
    ASSERT_EQ(csc->col_ptr[0], 0);
    ASSERT_EQ(csc->col_ptr[1], 2);
    ASSERT_EQ(csc->col_ptr[2], 3);
    ASSERT_EQ(csc->col_ptr[3], 5);

    /* Col 0: rows 0, 2 */
    ASSERT_EQ(csc->row_idx[0], 0);
    ASSERT_NEAR(csc->values[0], 1.0, 0.0);
    ASSERT_EQ(csc->row_idx[1], 2);
    ASSERT_NEAR(csc->values[1], 7.0, 0.0);

    sparse_csc_free(csc);
    sparse_free(A);
}

/* CSC round-trip */
static void test_csc_roundtrip(void) {
    SparseMatrix *A = sparse_create(3, 4);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 3, 2.0);
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 2, 2, 4.0);
    sparse_insert(A, 2, 3, 5.0);

    SparseCsc *csc = NULL;
    ASSERT_ERR(sparse_to_csc(A, &csc), SPARSE_OK);

    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csc(csc, &B), SPARSE_OK);
    ASSERT_NOT_NULL(B);

    ASSERT_EQ(sparse_rows(B), 3);
    ASSERT_EQ(sparse_cols(B), 4);
    ASSERT_EQ(sparse_nnz(B), 5);

    ASSERT_NEAR(sparse_get_phys(B, 0, 0), 1.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 0, 3), 2.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 1, 1), 3.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 2, 2), 4.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(B, 2, 3), 5.0, 0.0);

    sparse_csc_free(csc);
    sparse_free(A);
    sparse_free(B);
}

/* Public compressed-first constructor from CSC */
static void test_create_from_csc_entry_path(void) {
    idx_t col_ptr[] = {0, 2, 3, 5};
    idx_t row_idx[] = {0, 2, 1, 0, 2};
    double values[] = {1.0, 7.0, 5.0, 3.0, 9.0};
    SparseCsc csc = {
        .rows = 3,
        .cols = 3,
        .nnz = 5,
        .col_ptr = col_ptr,
        .row_idx = row_idx,
        .values = values,
    };

    SparseMatrix *A = sparse_create_from_csc(&csc);
    ASSERT_NOT_NULL(A);
    ASSERT_EQ(sparse_rows(A), 3);
    ASSERT_EQ(sparse_cols(A), 3);
    ASSERT_EQ(sparse_nnz(A), 5);
    ASSERT_NEAR(sparse_get_phys(A, 0, 0), 1.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 0, 2), 3.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 1, 1), 5.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 2, 0), 7.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 2, 2), 9.0, 0.0);

    sparse_free(A);
}

static void test_csc_diagnostic_constructor_rejects_bad_inputs(void) {
    idx_t col_ptr_good[] = {0, 1};
    idx_t row_idx_good[] = {0};
    double values_good[] = {2.0};
    SparseCsc good = {
        .rows = 1,
        .cols = 1,
        .nnz = 1,
        .col_ptr = col_ptr_good,
        .row_idx = row_idx_good,
        .values = values_good,
    };
    SparseMatrix *mat = NULL;

    ASSERT_ERR(sparse_from_csc(NULL, &mat), SPARSE_ERR_NULL);
    ASSERT_NULL(mat);
    ASSERT_ERR(sparse_from_csc(&good, NULL), SPARSE_ERR_NULL);

    SparseCsc bad_shape = good;
    bad_shape.cols = -1;
    ASSERT_ERR(sparse_from_csc(&bad_shape, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);
    ASSERT_NULL(sparse_create_from_csc(&bad_shape));

    SparseCsc bad_nnz = good;
    bad_nnz.nnz = -1;
    ASSERT_ERR(sparse_from_csc(&bad_nnz, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    SparseCsc missing_col_ptr = good;
    missing_col_ptr.col_ptr = NULL;
    ASSERT_ERR(sparse_from_csc(&missing_col_ptr, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    SparseCsc missing_row_idx = good;
    missing_row_idx.row_idx = NULL;
    ASSERT_ERR(sparse_from_csc(&missing_row_idx, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_ptr_nonzero_start[] = {1, 1};
    SparseCsc bad_start = good;
    bad_start.col_ptr = col_ptr_nonzero_start;
    ASSERT_ERR(sparse_from_csc(&bad_start, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_ptr_nonmonotonic[] = {0, 2, 1};
    SparseCsc bad_monotonic = good;
    bad_monotonic.cols = 2;
    bad_monotonic.nnz = 1;
    bad_monotonic.col_ptr = col_ptr_nonmonotonic;
    ASSERT_ERR(sparse_from_csc(&bad_monotonic, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_ptr_bad_end[] = {0, 0};
    SparseCsc bad_end = good;
    bad_end.col_ptr = col_ptr_bad_end;
    ASSERT_ERR(sparse_from_csc(&bad_end, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_idx_oob[] = {1};
    SparseCsc bad_index = good;
    bad_index.row_idx = row_idx_oob;
    ASSERT_ERR(sparse_from_csc(&bad_index, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t col_ptr_two[] = {0, 2};
    idx_t row_idx_duplicate[] = {0, 0};
    double values_two[] = {1.0, 2.0};
    SparseCsc bad_duplicate = {
        .rows = 2,
        .cols = 1,
        .nnz = 2,
        .col_ptr = col_ptr_two,
        .row_idx = row_idx_duplicate,
        .values = values_two,
    };
    ASSERT_ERR(sparse_from_csc(&bad_duplicate, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);

    idx_t row_idx_unsorted[] = {1, 0};
    SparseCsc bad_unsorted = bad_duplicate;
    bad_unsorted.row_idx = row_idx_unsorted;
    ASSERT_ERR(sparse_from_csc(&bad_unsorted, &mat), SPARSE_ERR_BADARG);
    ASSERT_NULL(mat);
}

static void test_csc_constructor_copies_caller_owned_arrays(void) {
    idx_t col_ptr[] = {0, 1, 2};
    idx_t row_idx[] = {0, 0};
    double values[] = {4.0, -1.0};
    SparseCsc csc = {
        .rows = 1,
        .cols = 2,
        .nnz = 2,
        .col_ptr = col_ptr,
        .row_idx = row_idx,
        .values = values,
    };

    SparseMatrix *A = NULL;
    ASSERT_ERR(sparse_from_csc(&csc, &A), SPARSE_OK);
    ASSERT_NOT_NULL(A);

    row_idx[0] = 1;
    values[0] = 99.0;
    ASSERT_NEAR(sparse_get_phys(A, 0, 0), 4.0, 0.0);
    ASSERT_NEAR(sparse_get_phys(A, 0, 1), -1.0, 0.0);

    sparse_free(A);
}

/* CSC NULL inputs */
static void test_csc_null(void) {
    SparseCsc *csc;
    SparseMatrix *mat;
    ASSERT_ERR(sparse_to_csc(NULL, &csc), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_from_csc(NULL, &mat), SPARSE_ERR_NULL);
    ASSERT_NULL(sparse_create_from_csc(NULL));
}

/* ═══════════════════════════════════════════════════════════════════════
 * SuiteSparse validation
 * ═══════════════════════════════════════════════════════════════════════ */

/* CSR round-trip on west0067 */
static void test_csr_suitesparse_west0067(void) {
    SparseMatrix *A = NULL;
    ASSERT_ERR(sparse_load_mm(&A, SS_DIR "/west0067.mtx"), SPARSE_OK);
    idx_t orig_nnz = sparse_nnz(A);

    SparseCsr *csr = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr), SPARSE_OK);
    ASSERT_EQ(csr->nnz, orig_nnz);
    ASSERT_EQ(csr->rows, 67);
    ASSERT_EQ(csr->cols, 67);

    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csr(csr, &B), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(B), orig_nnz);

    /* Verify sample entries match via CSR arrays */
    for (idx_t i = 0; i < 67; i++) {
        for (idx_t k = csr->row_ptr[i]; k < csr->row_ptr[i + 1]; k++) {
            ASSERT_NEAR(sparse_get_phys(B, i, csr->col_idx[k]), csr->values[k], 0.0);
        }
    }

    printf("    west0067: CSR round-trip OK, nnz=%d\n", (int)orig_nnz);

    sparse_csr_free(csr);
    sparse_free(A);
    sparse_free(B);
}

/* CSC on nos4 — verify column structure */
static void test_csc_suitesparse_nos4(void) {
    SparseMatrix *A = NULL;
    ASSERT_ERR(sparse_load_mm(&A, SS_DIR "/nos4.mtx"), SPARSE_OK);
    idx_t orig_nnz = sparse_nnz(A);

    SparseCsc *csc = NULL;
    ASSERT_ERR(sparse_to_csc(A, &csc), SPARSE_OK);
    ASSERT_EQ(csc->nnz, orig_nnz);
    ASSERT_EQ(csc->rows, 100);
    ASSERT_EQ(csc->cols, 100);

    /* Verify col_ptr is monotonic and sums to nnz */
    for (idx_t j = 0; j < 100; j++)
        ASSERT_TRUE(csc->col_ptr[j] <= csc->col_ptr[j + 1]);
    ASSERT_EQ(csc->col_ptr[100], orig_nnz);

    /* Round-trip */
    SparseMatrix *B = NULL;
    ASSERT_ERR(sparse_from_csc(csc, &B), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(B), orig_nnz);

    printf("    nos4: CSC round-trip OK, nnz=%d\n", (int)orig_nnz);

    sparse_csc_free(csc);
    sparse_free(A);
    sparse_free(B);
}

/* Transpose relationship: CSR of A should match CSC of A^T
 * Since we don't have sparse_transpose yet, build A and A^T manually */
static void test_csr_csc_transpose(void) {
    /* A = [[1, 0, 3], [0, 5, 0], [7, 0, 9]] */
    SparseMatrix *A = sparse_create(3, 3);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 2, 3.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 2, 0, 7.0);
    sparse_insert(A, 2, 2, 9.0);

    /* A^T = [[1, 0, 7], [0, 5, 0], [3, 0, 9]] */
    SparseMatrix *AT = sparse_create(3, 3);
    sparse_insert(AT, 0, 0, 1.0);
    sparse_insert(AT, 0, 2, 7.0);
    sparse_insert(AT, 1, 1, 5.0);
    sparse_insert(AT, 2, 0, 3.0);
    sparse_insert(AT, 2, 2, 9.0);

    SparseCsr *csr_A = NULL;
    ASSERT_ERR(sparse_to_csr(A, &csr_A), SPARSE_OK);

    SparseCsc *csc_AT = NULL;
    ASSERT_ERR(sparse_to_csc(AT, &csc_AT), SPARSE_OK);

    /* CSR of A and CSC of A^T should have same structure:
     * CSR row_ptr of A = CSC col_ptr of A^T
     * CSR col_idx of A = CSC row_idx of A^T
     * CSR values of A = CSC values of A^T */
    ASSERT_EQ(csr_A->nnz, csc_AT->nnz);
    for (idx_t i = 0; i <= 3; i++)
        ASSERT_EQ(csr_A->row_ptr[i], csc_AT->col_ptr[i]);
    for (idx_t k = 0; k < csr_A->nnz; k++) {
        ASSERT_EQ(csr_A->col_idx[k], csc_AT->row_idx[k]);
        ASSERT_NEAR(csr_A->values[k], csc_AT->values[k], 0.0);
    }

    sparse_csr_free(csr_A);
    sparse_csc_free(csc_AT);
    sparse_free(A);
    sparse_free(AT);
}

static void test_compressed_constructed_matrix_enters_lu_solve(void) {
    idx_t row_ptr[] = {0, 2, 4};
    idx_t col_idx[] = {0, 1, 0, 1};
    double values[] = {4.0, 1.0, 2.0, 3.0};
    SparseCsr csr = {
        .rows = 2,
        .cols = 2,
        .nnz = 4,
        .row_ptr = row_ptr,
        .col_idx = col_idx,
        .values = values,
    };

    SparseMatrix *A = sparse_create_from_csr(&csr);
    ASSERT_NOT_NULL(A);
    ASSERT_ERR(sparse_lu_factor(A, SPARSE_PIVOT_PARTIAL, 1e-12), SPARSE_OK);

    double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    ASSERT_ERR(sparse_lu_solve(A, b, x), SPARSE_OK);
    ASSERT_NEAR(x[0], 0.2, 1e-12);
    ASSERT_NEAR(x[1], 0.2, 1e-12);

    sparse_free(A);
}

static void test_csc_constructed_matrix_enters_cholesky_solve(void) {
    idx_t col_ptr[] = {0, 2, 4};
    idx_t row_idx[] = {0, 1, 0, 1};
    double values[] = {4.0, 1.0, 1.0, 3.0};
    SparseCsc csc = {
        .rows = 2,
        .cols = 2,
        .nnz = 4,
        .col_ptr = col_ptr,
        .row_idx = row_idx,
        .values = values,
    };

    SparseMatrix *A = sparse_create_from_csc(&csc);
    ASSERT_NOT_NULL(A);
    ASSERT_ERR(sparse_cholesky_factor(A), SPARSE_OK);

    double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    ASSERT_ERR(sparse_cholesky_solve(A, b, x), SPARSE_OK);
    ASSERT_NEAR(x[0], 2.0 / 11.0, 1e-12);
    ASSERT_NEAR(x[1], 3.0 / 11.0, 1e-12);

    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Test runner
 * ═══════════════════════════════════════════════════════════════════════ */

int main(void) {
    TEST_SUITE_BEGIN("CSR/CSC Conversion Tests");

    /* CSR */
    RUN_TEST(test_csr_known);
    RUN_TEST(test_csr_roundtrip);
    RUN_TEST(test_csr_empty);
    RUN_TEST(test_csr_dense);
    RUN_TEST(test_create_from_csr_entry_path);
    RUN_TEST(test_csr_diagnostic_constructor_rejects_bad_inputs);
    RUN_TEST(test_csr_constructor_copies_caller_owned_arrays);
    RUN_TEST(test_csr_null);

    /* CSC */
    RUN_TEST(test_csc_known);
    RUN_TEST(test_csc_roundtrip);
    RUN_TEST(test_create_from_csc_entry_path);
    RUN_TEST(test_csc_diagnostic_constructor_rejects_bad_inputs);
    RUN_TEST(test_csc_constructor_copies_caller_owned_arrays);
    RUN_TEST(test_csc_null);

    /* SuiteSparse validation */
    RUN_TEST(test_csr_suitesparse_west0067);
    RUN_TEST(test_csc_suitesparse_nos4);

    /* Transpose relationship */
    RUN_TEST(test_csr_csc_transpose);

    /* Bounded solver entry proof */
    RUN_TEST(test_compressed_constructed_matrix_enters_lu_solve);
    RUN_TEST(test_csc_constructed_matrix_enters_cholesky_solve);
    RUN_TEST(test_s231_csc_storage_bounds);
    RUN_TEST(test_s231_csc_export_count_guards);
    RUN_TEST(test_s231_csc_invalid_pointer_and_rows);
    RUN_TEST(test_s231_csc_partial_allocation_cleanup);
    RUN_TEST(test_s231_independent_oracle_seed);

    TEST_SUITE_END();
}
