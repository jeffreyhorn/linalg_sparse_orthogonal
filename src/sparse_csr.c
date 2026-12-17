#include "sparse_csr.h"
#include "sparse_alloc_internal.h"
#include "sparse_matrix_internal.h"

#include <stdlib.h>
#include <string.h>

/* ─── CSR free ───────────────────────────────────────────────────────── */

void sparse_csr_free(SparseCsr *csr) {
    if (!csr)
        return;
    free(csr->row_ptr);
    free(csr->col_idx);
    free(csr->values);
    free(csr);
}

/* ─── CSC free ───────────────────────────────────────────────────────── */

void sparse_csc_free(SparseCsc *csc) {
    if (!csc)
        return;
    free(csc->col_ptr);
    free(csc->row_idx);
    free(csc->values);
    free(csc);
}

/* ─── To CSR ─────────────────────────────────────────────────────────── */

sparse_err_t sparse_to_csr(const SparseMatrix *mat, SparseCsr **csr_out) {
    if (!csr_out)
        return SPARSE_ERR_NULL;
    *csr_out = NULL;
    if (!mat)
        return SPARSE_ERR_NULL;

    idx_t m = mat->rows;
    idx_t nc = mat->cols;
    idx_t nz = mat->nnz;

    SparseCsr *csr = malloc(sizeof(SparseCsr));
    if (!csr)
        return SPARSE_ERR_ALLOC;

    csr->rows = m;
    csr->cols = nc;
    csr->nnz = nz;
    csr->row_ptr = malloc((size_t)(m + 1) * sizeof(idx_t));
    csr->col_idx = malloc((size_t)(nz > 0 ? nz : 1) * sizeof(idx_t));
    csr->values = malloc((size_t)(nz > 0 ? nz : 1) * sizeof(double));

    if (!csr->row_ptr || !csr->col_idx || !csr->values) {
        sparse_csr_free(csr);
        return SPARSE_ERR_ALLOC;
    }

    /* Walk each row's linked list (already sorted by column) */
    idx_t pos = 0;
    for (idx_t i = 0; i < m; i++) {
        csr->row_ptr[i] = pos;
        Node *node = mat->row_headers[i];
        while (node) {
            csr->col_idx[pos] = node->col; // NOLINT(clang-analyzer-security.ArrayBound)
            csr->values[pos] = node->value;
            pos++;
            node = node->right;
        }
    }
    csr->row_ptr[m] = pos;

    *csr_out = csr;
    return SPARSE_OK;
}

/* ─── From CSR ───────────────────────────────────────────────────────── */

static sparse_err_t sparse_validate_csr(const SparseCsr *csr) {
    if (!csr)
        return SPARSE_ERR_NULL;

    if (csr->rows < 0 || csr->cols < 0 || csr->nnz < 0)
        return SPARSE_ERR_BADARG;

    if (!csr->row_ptr || (!csr->col_idx && csr->nnz > 0) || (!csr->values && csr->nnz > 0))
        return SPARSE_ERR_BADARG;

    idx_t m = csr->rows;
    idx_t nc = csr->cols;

    if (csr->row_ptr[0] != 0)
        return SPARSE_ERR_BADARG;

    /* Validate: row_ptr must be monotonically non-decreasing and in [0, nnz] */
    for (idx_t i = 0; i <= m; i++) {
        if (csr->row_ptr[i] < 0 || csr->row_ptr[i] > csr->nnz)
            return SPARSE_ERR_BADARG;
        if (i > 0 && csr->row_ptr[i] < csr->row_ptr[i - 1])
            return SPARSE_ERR_BADARG;
    }
    if (csr->row_ptr[m] != csr->nnz)
        return SPARSE_ERR_BADARG;

    /* Validate: col_idx in range */
    for (idx_t k = 0; k < csr->nnz; k++) {
        if (csr->col_idx[k] < 0 || csr->col_idx[k] >= nc)
            return SPARSE_ERR_BADARG;
    }

    /* Validate: col_idx within each row must be strictly increasing (no duplicates) */
    for (idx_t i = 0; i < m; i++) {
        for (idx_t k = csr->row_ptr[i] + 1; k < csr->row_ptr[i + 1]; k++) {
            if (csr->col_idx[k] <= csr->col_idx[k - 1])
                return SPARSE_ERR_BADARG;
        }
    }

    return SPARSE_OK;
}

static sparse_err_t sparse_build_from_csr(const SparseCsr *csr, SparseMatrix **mat_out) {
    if (!mat_out)
        return SPARSE_ERR_NULL;
    *mat_out = NULL;

    sparse_err_t validate_err = sparse_validate_csr(csr);
    if (validate_err != SPARSE_OK)
        return validate_err;

    idx_t m = csr->rows;
    idx_t nc = csr->cols;

    SparseMatrix *mat = sparse_create(m, nc);
    if (!mat)
        return SPARSE_ERR_ALLOC;

    for (idx_t i = 0; i < m; i++) {
        for (idx_t k = csr->row_ptr[i]; k < csr->row_ptr[i + 1]; k++) {
            sparse_err_t insert_err = sparse_insert(mat, i, csr->col_idx[k], csr->values[k]);
            if (insert_err != SPARSE_OK) {
                sparse_free(mat);
                return insert_err;
            }
        }
    }

    *mat_out = mat;
    return SPARSE_OK;
}

SparseMatrix *sparse_create_from_csr(const SparseCsr *csr) {
    SparseMatrix *mat = NULL;
    if (sparse_build_from_csr(csr, &mat) != SPARSE_OK)
        return NULL;
    return mat;
}

sparse_err_t sparse_from_csr(const SparseCsr *csr, SparseMatrix **mat_out) {
    return sparse_build_from_csr(csr, mat_out);
}

/* ─── To CSC ─────────────────────────────────────────────────────────── */

sparse_err_t sparse_to_csc(const SparseMatrix *mat, SparseCsc **csc_out) {
    if (!csc_out)
        return SPARSE_ERR_NULL;
    *csc_out = NULL;
    if (!mat)
        return SPARSE_ERR_NULL;

    idx_t m = mat->rows;
    idx_t nc = mat->cols;
    idx_t nz = mat->nnz;

    size_t columns = 0, pointer_count = 0, bytes = 0;
    if (m < 0 || nc < 0 || nz < 0)
        return SPARSE_ERR_BADARG;
    if (sparse_idx_to_size_checked(nc, &columns) ||
        sparse_size_add_overflow(columns, 1, &pointer_count) ||
        sparse_count_bytes_overflow(pointer_count, sizeof(idx_t), &bytes) ||
        sparse_idx_count_bytes_overflow(nz, sizeof(idx_t), &bytes) ||
        sparse_idx_count_bytes_overflow(nz, sizeof(double), &bytes))
        return SPARSE_ERR_ALLOC;

    SparseCsc *csc = NULL;
    if (sparse_calloc_array(1, sizeof(*csc), (void **)&csc) != SPARSE_OK)
        return SPARSE_ERR_ALLOC;

    csc->rows = m;
    csc->cols = nc;
    csc->nnz = nz;
    if (sparse_malloc_array(pointer_count, sizeof(idx_t), (void **)&csc->col_ptr) != SPARSE_OK ||
        sparse_malloc_idx_array(nz > 0 ? nz : 1, sizeof(idx_t), (void **)&csc->row_idx) !=
            SPARSE_OK ||
        sparse_malloc_idx_array(nz > 0 ? nz : 1, sizeof(double), (void **)&csc->values) !=
            SPARSE_OK) {
        sparse_csc_free(csc);
        return SPARSE_ERR_ALLOC;
    }

    /* Walk each column's linked list (already sorted by row) */
    idx_t pos = 0;
    for (idx_t j = 0; j < nc; j++) {
        csc->col_ptr[j] = pos;
        Node *node = mat->col_headers[j];
        while (node) {
            if (pos >= nz || node->row < 0 || node->row >= m) {
                sparse_csc_free(csc);
                return SPARSE_ERR_BADARG;
            }
            csc->row_idx[pos] = node->row; // NOLINT(clang-analyzer-security.ArrayBound)
            csc->values[pos] = node->value;
            pos++;
            node = node->down;
        }
    }
    csc->col_ptr[nc] = pos;
    if (pos != nz) {
        sparse_csc_free(csc);
        return SPARSE_ERR_BADARG;
    }

    *csc_out = csc;
    return SPARSE_OK;
}

/* ─── From CSC ───────────────────────────────────────────────────────── */

static sparse_err_t sparse_validate_csc(const SparseCsc *csc) {
    if (!csc)
        return SPARSE_ERR_NULL;

    if (csc->rows < 0 || csc->cols < 0 || csc->nnz < 0)
        return SPARSE_ERR_BADARG;

    if (!csc->col_ptr || (!csc->row_idx && csc->nnz > 0) || (!csc->values && csc->nnz > 0))
        return SPARSE_ERR_BADARG;

    idx_t m = csc->rows;
    idx_t nc = csc->cols;

    /* Prove storage sizes before inspecting caller arrays. The caller still
     * owns the obligation to supply the declared, representable lengths. */
    size_t columns = 0, pointer_count = 0, bytes = 0;
    if (sparse_idx_to_size_checked(nc, &columns) ||
        sparse_size_add_overflow(columns, 1, &pointer_count) ||
        sparse_count_bytes_overflow(pointer_count, sizeof(idx_t), &bytes) ||
        sparse_idx_count_bytes_overflow(csc->nnz, sizeof(idx_t), &bytes) ||
        sparse_idx_count_bytes_overflow(csc->nnz, sizeof(double), &bytes) ||
        sparse_idx_count_bytes_overflow(m, sizeof(Node *), &bytes) ||
        sparse_idx_count_bytes_overflow(m, sizeof(idx_t), &bytes) ||
        sparse_idx_count_bytes_overflow(nc, sizeof(Node *), &bytes))
        return SPARSE_ERR_ALLOC;

    if (csc->col_ptr[0] != 0)
        return SPARSE_ERR_BADARG;

    /* Validate: col_ptr must be monotonically non-decreasing and in [0, nnz] */
    for (idx_t j = 0; j < nc; j++) {
        if (csc->col_ptr[j + 1] < csc->col_ptr[j] || csc->col_ptr[j + 1] > csc->nnz)
            return SPARSE_ERR_BADARG;
    }
    if (csc->col_ptr[nc] != csc->nnz)
        return SPARSE_ERR_BADARG;

    /* Validate: row_idx in range */
    for (idx_t k = 0; k < csc->nnz; k++) {
        if (csc->row_idx[k] < 0 || csc->row_idx[k] >= m)
            return SPARSE_ERR_BADARG;
    }

    /* Validate: row_idx within each column must be strictly increasing (no duplicates) */
    for (idx_t j = 0; j < nc; j++) {
        idx_t start = csc->col_ptr[j];
        for (idx_t k = start; k < csc->col_ptr[j + 1]; k++) {
            if (k > start && csc->row_idx[k] <= csc->row_idx[k - 1])
                return SPARSE_ERR_BADARG;
        }
    }

    return SPARSE_OK;
}

static sparse_err_t sparse_build_from_csc(const SparseCsc *csc, SparseMatrix **mat_out) {
    if (!mat_out)
        return SPARSE_ERR_NULL;
    *mat_out = NULL;

    sparse_err_t validate_err = sparse_validate_csc(csc);
    if (validate_err != SPARSE_OK)
        return validate_err;

    idx_t m = csc->rows;
    idx_t nc = csc->cols;

    SparseMatrix *mat = sparse_create(m, nc);
    if (!mat)
        return SPARSE_ERR_ALLOC;

    for (idx_t j = 0; j < nc; j++) {
        for (idx_t k = csc->col_ptr[j]; k < csc->col_ptr[j + 1]; k++) {
            sparse_err_t insert_err = sparse_insert(mat, csc->row_idx[k], j, csc->values[k]);
            if (insert_err != SPARSE_OK) {
                sparse_free(mat);
                return insert_err;
            }
        }
    }

    *mat_out = mat;
    return SPARSE_OK;
}

SparseMatrix *sparse_create_from_csc(const SparseCsc *csc) {
    SparseMatrix *mat = NULL;
    if (sparse_build_from_csc(csc, &mat) != SPARSE_OK)
        return NULL;
    return mat;
}

sparse_err_t sparse_from_csc(const SparseCsc *csc, SparseMatrix **mat_out) {
    return sparse_build_from_csc(csc, mat_out);
}
