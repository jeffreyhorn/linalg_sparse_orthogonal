/* _POSIX_C_SOURCE 200809L: needed for `setenv` / `unsetenv` used by
 * the `tf_setenv` / `tf_unsetenv` macros from test_framework.h
 * (Sprint 29 Day 1 added `test_sparse_svd_lowrank_outer_product_matches_dense`
 * which mutates SPARSE_SVD_LOWRANK_OUTER).  Must be defined BEFORE
 * any system header is included so glibc's `<features.h>` sees it
 * on first inclusion. */
#if !defined(_WIN32) && (!defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L)
// NOLINTNEXTLINE(bugprone-reserved-identifier)
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparse_alloc_internal.h"
#include "sparse_bidiag.h"
#include "sparse_dense.h"
#include "sparse_lu.h"
#include "sparse_matrix.h"
#include "sparse_matrix_internal.h"
#include "sparse_qr.h"
#include "sparse_svd.h"
#include "sparse_svd_internal.h"
#include "sparse_types.h"
#include "sparse_vector.h"
#include "test_framework.h"
#define TF_ENABLE_EXTERNAL_REFERENCE_HELPER
#include "test_solver_helpers.h"
#include "test_svd_helpers.h"
#include "test_svd_selected_helpers.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef DATA_DIR
#define DATA_DIR "tests/data"
#endif
#define SS_DIR DATA_DIR "/suitesparse"
#define SVD_EXTERNAL_RECT_FULLRANK_ROWS 6
#define SVD_EXTERNAL_RECT_FULLRANK_COLS 4
#define SVD_EXTERNAL_RANKDEF_DUP_ROWS 5
#define SVD_EXTERNAL_RANKDEF_DUP_COLS 4
#define SVD_EXTERNAL_WIDE_FULLRANK_ROWS 4
#define SVD_EXTERNAL_WIDE_FULLRANK_COLS 6
#define SVD_EXTERNAL_WIDE_FULLRANK_SIGMA                                                           \
    ((SVD_EXTERNAL_WIDE_FULLRANK_ROWS < SVD_EXTERNAL_WIDE_FULLRANK_COLS)                           \
         ? SVD_EXTERNAL_WIDE_FULLRANK_ROWS                                                         \
         : SVD_EXTERNAL_WIDE_FULLRANK_COLS)

/* ═══════════════════════════════════════════════════════════════════════
 * Helpers
 * ═══════════════════════════════════════════════════════════════════════ */

static SparseMatrix *build_svd_external_ref_rect_fullrank_6x4(void) {
    static const double values[SVD_EXTERNAL_RECT_FULLRANK_ROWS][SVD_EXTERNAL_RECT_FULLRANK_COLS] = {
        {3.0, -1.0, 0.0, 2.0}, {0.0, 4.0, 1.0, -1.0},  {2.0, 0.0, 3.0, 0.5},
        {5.0, 3.0, 4.0, 1.5},  {-1.0, 5.0, 4.0, -0.5}, {3.0, 4.0, 7.0, 2.5},
    };

    SparseMatrix *A =
        sparse_create(SVD_EXTERNAL_RECT_FULLRANK_ROWS, SVD_EXTERNAL_RECT_FULLRANK_COLS);
    if (!A)
        return NULL;

    for (idx_t i = 0; i < SVD_EXTERNAL_RECT_FULLRANK_ROWS; i++) {
        for (idx_t j = 0; j < SVD_EXTERNAL_RECT_FULLRANK_COLS; j++) {
            if (values[i][j] != 0.0 && !tf_svd_insert_or_free(&A, i, j, values[i][j]))
                return NULL;
        }
    }
    return A;
}

static SparseMatrix *build_svd_external_ref_wide_fullrank_4x6(void) {
    static const double values[SVD_EXTERNAL_WIDE_FULLRANK_ROWS][SVD_EXTERNAL_WIDE_FULLRANK_COLS] = {
        {2.0, -1.0, 0.5, 3.0, -2.0, 1.0},
        {0.0, 4.0, -1.5, 2.0, 1.0, -0.5},
        {3.0, 0.0, 2.5, -1.0, 0.0, 4.0},
        {-2.0, 1.0, 3.0, 0.5, 2.0, -1.0},
    };

    SparseMatrix *A =
        sparse_create(SVD_EXTERNAL_WIDE_FULLRANK_ROWS, SVD_EXTERNAL_WIDE_FULLRANK_COLS);
    if (!A)
        return NULL;

    for (idx_t i = 0; i < SVD_EXTERNAL_WIDE_FULLRANK_ROWS; i++) {
        for (idx_t j = 0; j < SVD_EXTERNAL_WIDE_FULLRANK_COLS; j++) {
            if (values[i][j] != 0.0 && !tf_svd_insert_or_free(&A, i, j, values[i][j]))
                return NULL;
        }
    }
    return A;
}

static SparseMatrix *build_svd_external_ref_rankdef_duplicate_5x4(void) {
    static const double values[SVD_EXTERNAL_RANKDEF_DUP_ROWS][SVD_EXTERNAL_RANKDEF_DUP_COLS] = {
        {1.0, 2.0, 3.0, 0.0},  {0.0, 1.0, 1.0, 4.0},  {2.0, -1.0, 1.0, 1.0},
        {3.0, 0.0, 3.0, -2.0}, {-1.0, 1.0, 0.0, 2.0},
    };

    SparseMatrix *A = sparse_create(SVD_EXTERNAL_RANKDEF_DUP_ROWS, SVD_EXTERNAL_RANKDEF_DUP_COLS);
    if (!A)
        return NULL;

    for (idx_t i = 0; i < SVD_EXTERNAL_RANKDEF_DUP_ROWS; i++) {
        for (idx_t j = 0; j < SVD_EXTERNAL_RANKDEF_DUP_COLS; j++) {
            if (values[i][j] != 0.0 && !tf_svd_insert_or_free(&A, i, j, values[i][j]))
                return NULL;
        }
    }
    return A;
}

static int read_svd_external_reference_singular_values(const char *fixture_key, double *sigma_out,
                                                       idx_t n, char *reason, size_t reason_cap) {
    if (!reason || reason_cap == 0)
        return TF_EXTERNAL_REFERENCE_ERROR;
    if (!fixture_key || !sigma_out) {
        snprintf(reason, reason_cap, "external SVD reference invalid arguments");
        return TF_EXTERNAL_REFERENCE_ERROR;
    }
    if (strcmp(fixture_key, "svd_rect_fullrank_6x4") != 0 &&
        strcmp(fixture_key, "svd_rankdef_duplicate_5x4") != 0 &&
        strcmp(fixture_key, "svd_wide_fullrank_4x6") != 0 &&
        strcmp(fixture_key, "partial_svd_diag6_k2") != 0 &&
        strcmp(fixture_key, "partial_svd_tall_diag_8x5_k3") != 0 &&
        strcmp(fixture_key, "partial_svd_nonsym_rect10x8_k3") != 0) {
        snprintf(reason, reason_cap, "unsupported external SVD reference fixture key: %s",
                 fixture_key);
        return TF_EXTERNAL_REFERENCE_ERROR;
    }

    char cmd[256];
    int written =
        snprintf(cmd, sizeof(cmd), "python3 tests/svd_external_dense_reference.py %s", fixture_key);
    if (written < 0 || (size_t)written >= sizeof(cmd)) {
        snprintf(reason, reason_cap, "external SVD reference command overflow");
        return TF_EXTERNAL_REFERENCE_ERROR;
    }

    return (int)tf_read_external_reference_vector(cmd, "external SVD reference", sigma_out, n,
                                                  reason, reason_cap);
}

/**
 * Compute ||A - U*B*V^T|| using explicit U (m×k), V (n×k), and bidiag B.
 * B is k×k upper bidiagonal (diag + superdiag).
 */
static double gk_reconstruction_error(const SparseMatrix *A, const double *U, const double *V,
                                      const double *diag, const double *superdiag, idx_t m, idx_t n,
                                      idx_t k) {
    /* Compute U*B: (m×k) * (k×k upper bidiagonal) = m×k */
    double *UB = calloc((size_t)m * (size_t)k, sizeof(double));
    if (!UB)
        return HUGE_VAL;
    for (idx_t j = 0; j < k; j++) {
        /* B(j,j) = diag[j] */
        for (idx_t i = 0; i < m; i++)
            UB[(size_t)j * (size_t)m + (size_t)i] += U[(size_t)j * (size_t)m + (size_t)i] * diag[j];
        /* B(j, j+1) = superdiag[j] if j < k-1 */
        if (j < k - 1) {
            for (idx_t i = 0; i < m; i++)
                UB[(size_t)(j + 1) * (size_t)m + (size_t)i] +=
                    U[(size_t)j * (size_t)m + (size_t)i] * superdiag[j];
        }
    }

    /* Now compute (U*B)*V^T: m×k * k×n = m×n */
    /* Result[i][j] = sum_p UB[i][p] * V[j][p] (V is n×k col-major) */
    double maxerr = 0.0;
    for (idx_t i = 0; i < m; i++) {
        for (idx_t j = 0; j < n; j++) {
            double val = 0.0;
            for (idx_t p = 0; p < k; p++)
                val += UB[(size_t)p * (size_t)m + (size_t)i] * V[(size_t)p * (size_t)n + (size_t)j];
            double a_val = sparse_get_phys(A, i, j);
            double e = fabs(a_val - val);
            if (e > maxerr)
                maxerr = e;
        }
    }

    free(UB);
    return maxerr;
}

/* ═══════════════════════════════════════════════════════════════════════
 * Golub-Kahan extraction tests (Sprint 8 Day 4)
 * ═══════════════════════════════════════════════════════════════════════ */

/* Extract U, V from 3×3 bidiag and verify reconstruction */
static void test_gk_extract_3x3(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 2.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 0, 2, 3.0);
    sparse_insert(A, 1, 0, 4.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 1, 2, 6.0);
    sparse_insert(A, 2, 0, 7.0);
    sparse_insert(A, 2, 1, 8.0);
    sparse_insert(A, 2, 2, 9.0);

    sparse_bidiag_t bd;
    sparse_err_t err = sparse_bidiag_factor(A, &bd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    idx_t k = 3;
    double *U = calloc(3 * 3, sizeof(double));
    double *V = calloc(3 * 3, sizeof(double));
    ASSERT_NOT_NULL(U);
    ASSERT_NOT_NULL(V);
    if (!U || !V) {
        free(U);
        free(V);
        sparse_bidiag_free(&bd);
        sparse_free(A);
        return;
    }

    ASSERT_ERR(sparse_svd_extract_uv(&bd, U, V), SPARSE_OK);

    double recon = gk_reconstruction_error(A, U, V, bd.diag, bd.superdiag, 3, 3, k);
    printf("    GK 3x3: recon=%.3e\n", recon);
    ASSERT_TRUE(recon < 1e-10);

    free(U);
    free(V);
    sparse_bidiag_free(&bd);
    sparse_free(A);
}

/* Tall 10×5 */
static void test_gk_extract_tall(void) {
    idx_t m = 10, nc = 5;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        for (idx_t j = 0; j < nc; j++)
            if (i == j || (i + j) % 3 == 0)
                sparse_insert(A, i, j, (double)(i * nc + j + 1));

    sparse_bidiag_t bd;
    sparse_err_t err = sparse_bidiag_factor(A, &bd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    idx_t k = nc;
    double *U = calloc((size_t)m * (size_t)k, sizeof(double));
    double *V = calloc((size_t)nc * (size_t)k, sizeof(double));
    ASSERT_NOT_NULL(U);
    ASSERT_NOT_NULL(V);
    if (!U || !V) {
        free(U);
        free(V);
        sparse_bidiag_free(&bd);
        sparse_free(A);
        return;
    }

    ASSERT_ERR(sparse_svd_extract_uv(&bd, U, V), SPARSE_OK);

    double recon = gk_reconstruction_error(A, U, V, bd.diag, bd.superdiag, m, nc, k);
    printf("    GK 10x5: recon=%.3e\n", recon);
    ASSERT_TRUE(recon < 1e-10);

    free(U);
    free(V);
    sparse_bidiag_free(&bd);
    sparse_free(A);
}

/* Wide 5×10 (uses transposed bidiag) */
static void test_gk_extract_wide(void) {
    idx_t m = 5, nc = 10;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        for (idx_t j = 0; j < nc; j++)
            if (i == j || j == i + 5)
                sparse_insert(A, i, j, (double)(i + j + 1));

    sparse_bidiag_t bd;
    sparse_err_t err = sparse_bidiag_factor(A, &bd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    idx_t k = m; /* min(5, 10) = 5 */
    double *U = calloc((size_t)m * (size_t)k, sizeof(double));
    double *V = calloc((size_t)nc * (size_t)k, sizeof(double));
    ASSERT_NOT_NULL(U);
    ASSERT_NOT_NULL(V);
    if (!U || !V) {
        free(U);
        free(V);
        sparse_bidiag_free(&bd);
        sparse_free(A);
        return;
    }

    ASSERT_ERR(sparse_svd_extract_uv(&bd, U, V), SPARSE_OK);

    if (!bd.transposed) {
        double recon = gk_reconstruction_error(A, U, V, bd.diag, bd.superdiag, m, nc, k);
        printf("    GK 5x10: recon=%.3e\n", recon);
        ASSERT_TRUE(recon < 1e-10);
    } else {
        printf("    GK 5x10 (wide, transposed bidiag): skipping recon check\n");
    }

    free(U);
    free(V);
    sparse_bidiag_free(&bd);
    sparse_free(A);
}

/* Basic SVD compute (singular values only) */
static void test_svd_basic_sigma(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Diagonal matrix: singular values = |diagonal| */
    sparse_insert(A, 0, 0, 3.0);
    sparse_insert(A, 1, 1, -5.0);
    sparse_insert(A, 2, 2, 1.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, 3);
    ASSERT_NOT_NULL(svd.sigma);
    /* Descending order: 5, 3, 1 */
    printf("    SVD sigma: %.3f, %.3f, %.3f\n", svd.sigma[0], svd.sigma[1], svd.sigma[2]);
    ASSERT_NEAR(svd.sigma[0], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 3.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 1.0, 1e-10);
    ASSERT_TRUE(svd.U == NULL); /* compute_uv=0 by default */

    sparse_svd_free(&svd);
    sparse_free(A);
}

static void test_svd_external_dense_reference_rect_fullrank_6x4(void) {
#ifdef _WIN32
    SKIP_TEST("external SVD dense reference helper is not enabled on Windows");
#else
    double sigma_ref[SVD_EXTERNAL_RECT_FULLRANK_COLS] = {0.0};
    char reason[256] = {0};
    int ref_status = read_svd_external_reference_singular_values("svd_rect_fullrank_6x4", sigma_ref,
                                                                 SVD_EXTERNAL_RECT_FULLRANK_COLS,
                                                                 reason, sizeof(reason));
    if (ref_status == TF_EXTERNAL_REFERENCE_SKIP)
        SKIP_TEST(reason);
    if (ref_status != TF_EXTERNAL_REFERENCE_OK) {
        TF_FAIL_("external SVD reference failed: %s", reason);
        return;
    }

    SparseMatrix *A = build_svd_external_ref_rect_fullrank_6x4();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, SVD_EXTERNAL_RECT_FULLRANK_COLS);
    ASSERT_NOT_NULL(svd.sigma);
    if (!svd.sigma) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    double max_diff = 0.0;
    for (idx_t i = 0; i < SVD_EXTERNAL_RECT_FULLRANK_COLS; i++) {
        double diff = fabs(svd.sigma[i] - sigma_ref[i]);
        if (diff > max_diff)
            max_diff = diff;
    }
    printf("    external SVD dense ref rect_fullrank_6x4: max |sigma-sigma_ref| = %.3e\n",
           max_diff);
    ASSERT_TRUE(max_diff < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
#endif
}

static void test_svd_external_dense_reference_rankdef_duplicate_5x4(void) {
#ifdef _WIN32
    SKIP_TEST("external SVD dense reference helper is not enabled on Windows");
#else
    double sigma_ref[SVD_EXTERNAL_RANKDEF_DUP_COLS] = {0.0};
    char reason[256] = {0};
    int ref_status = read_svd_external_reference_singular_values(
        "svd_rankdef_duplicate_5x4", sigma_ref, SVD_EXTERNAL_RANKDEF_DUP_COLS, reason,
        sizeof(reason));
    if (ref_status == TF_EXTERNAL_REFERENCE_SKIP)
        SKIP_TEST(reason);
    if (ref_status != TF_EXTERNAL_REFERENCE_OK) {
        TF_FAIL_("external SVD reference failed: %s", reason);
        return;
    }

    SparseMatrix *A = build_svd_external_ref_rankdef_duplicate_5x4();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, SVD_EXTERNAL_RANKDEF_DUP_COLS);
    ASSERT_NOT_NULL(svd.sigma);
    if (!svd.sigma) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    double max_positive_diff = 0.0;
    for (idx_t i = 0; i < SVD_EXTERNAL_RANKDEF_DUP_COLS - 1; i++) {
        double diff = fabs(svd.sigma[i] - sigma_ref[i]);
        if (diff > max_positive_diff)
            max_positive_diff = diff;
    }
    double smallest_sigma = fabs(svd.sigma[SVD_EXTERNAL_RANKDEF_DUP_COLS - 1]);
    double smallest_ref = fabs(sigma_ref[SVD_EXTERNAL_RANKDEF_DUP_COLS - 1]);
    printf("    external SVD dense ref rankdef_duplicate_5x4: max positive diff = %.3e, "
           "smallest sigma/ref = %.3e/%.3e\n",
           max_positive_diff, smallest_sigma, smallest_ref);
    ASSERT_TRUE(max_positive_diff < 1e-8);
    ASSERT_TRUE(smallest_sigma < 1e-8);
    ASSERT_TRUE(smallest_ref < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
#endif
}

static void test_svd_external_dense_reference_wide_fullrank_4x6(void) {
#ifdef _WIN32
    SKIP_TEST("external SVD dense reference helper is not enabled on Windows");
#else
    double sigma_ref[SVD_EXTERNAL_WIDE_FULLRANK_SIGMA] = {0.0};
    char reason[256] = {0};
    int ref_status = read_svd_external_reference_singular_values("svd_wide_fullrank_4x6", sigma_ref,
                                                                 SVD_EXTERNAL_WIDE_FULLRANK_SIGMA,
                                                                 reason, sizeof(reason));
    if (ref_status == TF_EXTERNAL_REFERENCE_SKIP)
        SKIP_TEST(reason);
    if (ref_status != TF_EXTERNAL_REFERENCE_OK) {
        TF_FAIL_("external SVD reference failed: %s", reason);
        return;
    }

    SparseMatrix *A = build_svd_external_ref_wide_fullrank_4x6();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, SVD_EXTERNAL_WIDE_FULLRANK_SIGMA);
    ASSERT_NOT_NULL(svd.sigma);
    if (!svd.sigma) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    double max_diff = 0.0;
    for (idx_t i = 0; i < SVD_EXTERNAL_WIDE_FULLRANK_SIGMA; i++) {
        double diff = fabs(svd.sigma[i] - sigma_ref[i]);
        if (diff > max_diff)
            max_diff = diff;
    }
    printf("    external SVD dense ref wide_fullrank_4x6: max |sigma-sigma_ref| = %.3e\n",
           max_diff);
    ASSERT_TRUE(max_diff < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
#endif
}

/* ═══════════════════════════════════════════════════════════════════════
 * Golub-Kahan validation tests (Sprint 8 Day 5)
 * ═══════════════════════════════════════════════════════════════════════ */

static void assert_svd_cond_near(const SparseMatrix *A, double expected, double tol,
                                 const char *label) {
    sparse_err_t err;
    double c = sparse_cond(A, &err);
    ASSERT_EQ(err, SPARSE_OK);
    printf("    cond(%s) = %.2e\n", label, c);
    ASSERT_NEAR(c, expected, tol);
}

static void assert_svd_cond_inf(const SparseMatrix *A, const char *label) {
    sparse_err_t err;
    double c = sparse_cond(A, &err);
    ASSERT_EQ(err, SPARSE_OK);
    printf("    cond(%s) = %f\n", label, c);
    ASSERT_TRUE(isinf(c) && c > 0.0);
}

/* Helper: extract U/V and check reconstruction + orthogonality */
static void validate_gk(const SparseMatrix *A, const char *name) {
    idx_t m = sparse_rows(A);
    idx_t n = sparse_cols(A);
    idx_t k = (m < n) ? m : n;

    sparse_bidiag_t bd;
    sparse_err_t err = sparse_bidiag_factor(A, &bd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK)
        return;

    double *U = calloc((size_t)m * (size_t)k, sizeof(double));
    double *V = calloc((size_t)n * (size_t)k, sizeof(double));
    ASSERT_NOT_NULL(U);
    ASSERT_NOT_NULL(V);
    if (!U || !V) {
        free(U);
        free(V);
        sparse_bidiag_free(&bd);
        return;
    }

    ASSERT_ERR(sparse_svd_extract_uv(&bd, U, V), SPARSE_OK);

    /* For transposed (wide) matrices, bd.diag/superdiag are B_t (A^T's bidiag).
     * gk_reconstruction_error assumes upper-bidiagonal for A, so only enforce
     * reconstruction for the non-transposed case. U/V orthogonality is checked
     * either way. End-to-end wide SVD reconstruction is validated by
     * test_svd_wide_5x10_uv. */
    double recon = nan("");
    if (!bd.transposed)
        recon = gk_reconstruction_error(A, U, V, bd.diag, bd.superdiag, m, n, k);
    double u_orth = tf_dense_column_orthogonality_error(U, m, k);
    double v_orth = tf_dense_column_orthogonality_error(V, n, k);

    printf("    GK %s: recon=%.3e, U_orth=%.3e, V_orth=%.3e\n", name, recon, u_orth, v_orth);
    if (!bd.transposed)
        ASSERT_TRUE(recon < 1e-10);
    ASSERT_TRUE(u_orth < 1e-10);
    ASSERT_TRUE(v_orth < 1e-10);

    free(U);
    free(V);
    sparse_bidiag_free(&bd);
}

/* Square 5×5 with orthogonality check */
static void test_gk_square_5x5(void) {
    SparseMatrix *A = sparse_create(5, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 2.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 1, 0, 1.0);
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 1, 2, 1.0);
    sparse_insert(A, 2, 1, 1.0);
    sparse_insert(A, 2, 2, 4.0);
    sparse_insert(A, 2, 3, 1.0);
    sparse_insert(A, 3, 2, 1.0);
    sparse_insert(A, 3, 3, 5.0);
    sparse_insert(A, 3, 4, 1.0);
    sparse_insert(A, 4, 3, 1.0);
    sparse_insert(A, 4, 4, 6.0);
    validate_gk(A, "5x5");
    sparse_free(A);
}

/* Tall 10×5 with orthogonality */
static void test_gk_tall_ortho(void) {
    idx_t m = 10, nc = 5;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        for (idx_t j = 0; j < nc; j++)
            if (i == j || (i + j) % 3 == 0)
                sparse_insert(A, i, j, (double)(i * nc + j + 1));
    validate_gk(A, "10x5");
    sparse_free(A);
}

/* Wide 5×10 with orthogonality */
static void test_gk_wide_ortho(void) {
    idx_t m = 5, nc = 10;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        for (idx_t j = 0; j < nc; j++)
            if (i == j || j == i + 5)
                sparse_insert(A, i, j, (double)(i + j + 1));
    validate_gk(A, "5x10");
    sparse_free(A);
}

/* Rank-deficient 6×4 (col1 = col0) */
static void test_gk_rank_deficient(void) {
    SparseMatrix *A = sparse_create(6, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < 6; i++) {
        sparse_insert(A, i, 0, (double)(i + 1));
        sparse_insert(A, i, 1, (double)(i + 1)); /* duplicate */
        sparse_insert(A, i, 2, (double)(i * 2 + 1));
        sparse_insert(A, i, 3, (double)(i + 3));
    }
    validate_gk(A, "rank-def 6x4");
    sparse_free(A);
}

/* nos4 (100×100 SPD) */
static void test_gk_nos4(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, SS_DIR "/nos4.mtx");
    ASSERT_ERR(lerr, SPARSE_OK);
    if (lerr != SPARSE_OK || !A)
        return;
    validate_gk(A, "nos4");
    sparse_free(A);
}

/* west0067 (67×67 unsymmetric) */
static void test_gk_west0067(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, SS_DIR "/west0067.mtx");
    ASSERT_ERR(lerr, SPARSE_OK);
    if (lerr != SPARSE_OK || !A)
        return;
    validate_gk(A, "west0067");
    sparse_free(A);
}

/* 1×1 trivial */
static void test_gk_1x1(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 7.0);

    sparse_bidiag_t bd;
    sparse_err_t err = sparse_bidiag_factor(A, &bd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    double U_val = 0.0, V_val = 0.0;
    ASSERT_ERR(sparse_svd_extract_uv(&bd, &U_val, &V_val), SPARSE_OK);

    printf("    GK 1x1: U=%.3f, V=%.3f, diag=%.3f\n", U_val, V_val, bd.diag[0]);
    /* U*diag*V^T should equal 7 */
    ASSERT_NEAR(U_val * bd.diag[0] * V_val, 7.0, 1e-10);

    sparse_bidiag_free(&bd);
    sparse_free(A);
}

/* SVD compute with U/V */
static void test_svd_with_uv(void) {
    SparseMatrix *A = sparse_create(4, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 1, 2.0);
    sparse_insert(A, 1, 0, 3.0);
    sparse_insert(A, 1, 1, 4.0);
    sparse_insert(A, 1, 2, 5.0);
    sparse_insert(A, 2, 2, 6.0);
    sparse_insert(A, 3, 0, 1.0);
    sparse_insert(A, 3, 2, 2.0);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, 3);
    ASSERT_NOT_NULL(svd.sigma);
    ASSERT_NOT_NULL(svd.U);
    ASSERT_NOT_NULL(svd.Vt);
    if (!svd.U || !svd.Vt) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    /* Verify U*diag(sigma)*Vt ≈ A.  Economy storage: U ld=4, Vt ld=k=3. */
    double maxerr = tf_svd_reconstruction_max_error(A, &svd, 4, 3);
    printf("    SVD 4x3 with UV: recon=%.3e, sigma=[%.3f, %.3f, %.3f]\n", maxerr, svd.sigma[0],
           svd.sigma[1], svd.sigma[2]);
    /* Reconstruction should be tight now that bulge chase and 2x2 SVD are fixed */
    ASSERT_TRUE(maxerr < 1e-10);

    /* Singular values positive and descending */
    ASSERT_TRUE(svd.sigma[0] >= svd.sigma[1]);
    ASSERT_TRUE(svd.sigma[1] >= svd.sigma[2]);
    ASSERT_TRUE(svd.sigma[2] >= 0.0);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Bidiagonal SVD iteration tests (Sprint 8 Day 6)
 * ═══════════════════════════════════════════════════════════════════════ */

/* Diagonal bidiagonal: already converged, singular values = |diag| */
static void test_bidiag_svd_diagonal(void) {
    double diag[] = {5.0, -3.0, 1.0};
    double super[] = {0.0, 0.0};
    ASSERT_ERR(bidiag_svd_iterate(diag, super, 3, NULL, 0, NULL, 0, 0, 0), SPARSE_OK);
    /* Should be non-negative */
    ASSERT_NEAR(diag[0], 5.0, 1e-14);
    ASSERT_NEAR(diag[1], 3.0, 1e-14);
    ASSERT_NEAR(diag[2], 1.0, 1e-14);
}

/* 2×2 bidiagonal: known singular values */
static void test_bidiag_svd_2x2(void) {
    /* B = [[3, 1], [0, 4]]
     * B^T*B = [[9, 3], [3, 17]]
     * eigenvalues of B^T*B: singular values = sqrt(eigenvalues) */
    double diag[] = {3.0, 4.0};
    double super[] = {1.0};
    ASSERT_ERR(bidiag_svd_iterate(diag, super, 2, NULL, 0, NULL, 0, 0, 0), SPARSE_OK);

    /* Sort descending for comparison */
    if (diag[0] < diag[1]) {
        double t = diag[0];
        diag[0] = diag[1];
        diag[1] = t;
    }

    /* Analytical: eigenvalues of B^T*B = (26 ± sqrt(100+9))/2... compute numerically */
    double l1, l2;
    eigen2x2(9.0, 3.0, 17.0, &l1, &l2);
    double s1 = sqrt(l2); /* larger */
    double s2 = sqrt(l1); /* smaller */

    printf("    bidiag SVD 2x2: [%.6f, %.6f] expected [%.6f, %.6f]\n", diag[0], diag[1], s1, s2);
    ASSERT_NEAR(diag[0], s1, 1e-10);
    ASSERT_NEAR(diag[1], s2, 1e-10);
}

/* 3×3 bidiagonal with U/V accumulation */
static void test_bidiag_svd_3x3_uv(void) {
    double diag[] = {4.0, 3.0, 2.0};
    double super[] = {1.0, 1.0};

    /* Start with U = I_3, V = I_3 */
    double U[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double V[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    ASSERT_ERR(bidiag_svd_iterate(diag, super, 3, U, 3, V, 3, 0, 0), SPARSE_OK);

    /* Verify U*diag(sigma)*V^T ≈ original B */
    /* Original B: [[4,1,0],[0,3,1],[0,0,2]] */
    double orig[3][3] = {{4, 1, 0}, {0, 3, 1}, {0, 0, 2}};
    double maxerr = 0.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double val = 0.0;
            for (int p = 0; p < 3; p++)
                val += U[p * 3 + i] * diag[p] * V[p * 3 + j];
            double e = fabs(orig[i][j] - val);
            if (e > maxerr)
                maxerr = e;
        }
    }
    printf("    bidiag SVD 3x3 UV recon: %.3e, sigma=[%.4f, %.4f, %.4f]\n", maxerr, diag[0],
           diag[1], diag[2]);
    ASSERT_TRUE(maxerr < 1e-10);
    /* All singular values positive */
    ASSERT_TRUE(diag[0] >= 0.0);
    ASSERT_TRUE(diag[1] >= 0.0);
    ASSERT_TRUE(diag[2] >= 0.0);
}

/* k=1: trivial */
static void test_bidiag_svd_k1(void) {
    double diag[] = {-7.0};
    ASSERT_ERR(bidiag_svd_iterate(diag, NULL, 1, NULL, 0, NULL, 0, 0, 0), SPARSE_OK);
    ASSERT_NEAR(diag[0], 7.0, 1e-14);
}

/* ═══════════════════════════════════════════════════════════════════════
 * SVD convergence tests (Sprint 8 Day 7)
 * ═══════════════════════════════════════════════════════════════════════ */

/* SVD of diagonal: exact singular values */
static void test_svd_diagonal_5x5(void) {
    const double diag[5] = {7.0, -3.0, 5.0, 1.0, -9.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(5, 5, diag, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    /* Descending: 9, 7, 5, 3, 1 */
    printf("    SVD diag 5x5: [%.3f, %.3f, %.3f, %.3f, %.3f]\n", svd.sigma[0], svd.sigma[1],
           svd.sigma[2], svd.sigma[3], svd.sigma[4]);
    ASSERT_NEAR(svd.sigma[0], 9.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 7.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[3], 3.0, 1e-10);
    ASSERT_NEAR(svd.sigma[4], 1.0, 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD sum of squared sigmas = trace(A^T*A) */
static void test_svd_trace_invariant(void) {
    SparseMatrix *A = sparse_create(4, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 1, 2.0);
    sparse_insert(A, 1, 0, 3.0);
    sparse_insert(A, 1, 1, 4.0);
    sparse_insert(A, 1, 2, 5.0);
    sparse_insert(A, 2, 2, 6.0);
    sparse_insert(A, 3, 0, 1.0);
    sparse_insert(A, 3, 2, 2.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    /* Sum of sigma^2 should equal sum of squared entries of A (Frobenius norm squared) */
    double frob_sq = 1 + 4 + 9 + 16 + 25 + 36 + 1 + 4; /* = 96 */
    double sigma_sq_sum = 0.0;
    for (idx_t i = 0; i < svd.k; i++)
        sigma_sq_sum += svd.sigma[i] * svd.sigma[i];

    printf("    SVD trace: sum(sigma^2)=%.3f, ||A||_F^2=%.3f\n", sigma_sq_sum, frob_sq);
    ASSERT_NEAR(sigma_sq_sum, frob_sq, 1e-8);

    /* All positive and descending */
    for (idx_t i = 0; i < svd.k; i++)
        ASSERT_TRUE(svd.sigma[i] >= 0.0);
    for (idx_t i = 1; i < svd.k; i++)
        ASSERT_TRUE(svd.sigma[i] <= svd.sigma[i - 1] + 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-1 matrix: only one nonzero singular value */
static void test_svd_rank1(void) {
    SparseMatrix *A = tf_svd_make_rank1_row_progression(4, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: u*v^T where u=[1,2,3,4], v=[1,1,1] */

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    printf("    SVD rank-1: [%.4f, %.4f, %.4f]\n", svd.sigma[0], svd.sigma[1], svd.sigma[2]);
    /* sigma[0] should be ||u||*||v|| = sqrt(30)*sqrt(3) ≈ 9.487 */
    double expected = sqrt(30.0) * sqrt(3.0);
    ASSERT_TRUE(fabs(svd.sigma[0] - expected) < 1e-6);
    /* sigma[1] and sigma[2] should be ~0 */
    ASSERT_TRUE(svd.sigma[1] < 1e-8);
    ASSERT_TRUE(svd.sigma[2] < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-1 matrix with UV reconstruction */
static void test_svd_rank1_uv(void) {
    SparseMatrix *A = tf_svd_make_rank1_row_progression(4, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: u*v^T where u=[1,2,3,4], v=[1,1,1] */

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1, .max_iter = 0, .tol = 0.0};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    idx_t k = svd.k;
    /* Economy storage: U ld=4, Vt ld=k. */
    double max_err = tf_svd_reconstruction_max_error(A, &svd, 4, k);
    printf("    SVD rank-1 UV reconstruction error: %.2e\n", max_err);
    ASSERT_TRUE(max_err < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-2 matrix in 5x5: exactly two nonzero singular values */
static void test_svd_rank2(void) {
    SparseMatrix *A = sparse_create(5, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* A = u1*v1^T + u2*v2^T where:
     * u1=[1,0,1,0,1], v1=[1,1,0,0,0]
     * u2=[0,1,0,1,0], v2=[0,0,1,1,0] */
    if (!tf_svd_insert_or_free(&A, 0, 0, 1.0) || !tf_svd_insert_or_free(&A, 0, 1, 1.0) ||
        !tf_svd_insert_or_free(&A, 1, 2, 1.0) || !tf_svd_insert_or_free(&A, 1, 3, 1.0))
        return;
    sparse_insert(A, 2, 0, 1.0);
    sparse_insert(A, 2, 1, 1.0);
    sparse_insert(A, 3, 2, 1.0);
    sparse_insert(A, 3, 3, 1.0);
    sparse_insert(A, 4, 0, 1.0);
    sparse_insert(A, 4, 1, 1.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    printf("    SVD rank-2: [%.4f, %.4f, %.4f, %.4f, %.4f]\n", svd.sigma[0], svd.sigma[1],
           svd.sigma[2], svd.sigma[3], svd.sigma[4]);
    /* Exactly two nonzero singular values */
    ASSERT_TRUE(svd.sigma[0] > 0.1);
    ASSERT_TRUE(svd.sigma[1] > 0.1);
    ASSERT_TRUE(svd.sigma[2] < 1e-10);
    ASSERT_TRUE(svd.sigma[3] < 1e-10);
    ASSERT_TRUE(svd.sigma[4] < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* 10x10 rank-5: five nonzero + five near-zero singular values */
static void test_svd_rank5_in_10x10(void) {
    SparseMatrix *A = sparse_create(10, 10);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Build rank-5 matrix: A = sum_{r=0}^{4} (r+1)*e_r*e_r^T
     * where e_r is the r-th standard basis vector.
     * This is a diagonal matrix with 5 nonzeros. */
    for (idx_t i = 0; i < 5; i++)
        sparse_insert(A, i, i, (double)(i + 1));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    /* sigma = [5, 4, 3, 2, 1, 0, 0, 0, 0, 0] (descending) */
    ASSERT_NEAR(svd.sigma[0], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 4.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 3.0, 1e-10);
    ASSERT_NEAR(svd.sigma[3], 2.0, 1e-10);
    ASSERT_NEAR(svd.sigma[4], 1.0, 1e-10);
    for (idx_t i = 5; i < 10; i++)
        ASSERT_TRUE(svd.sigma[i] < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-1 square matrix: zero-diagonal chase on square bidiagonal */
static void test_svd_rank1_square(void) {
    SparseMatrix *A = sparse_create(5, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: all entries = row index + 1 (u=[1,2,3,4,5], v=[1,1,1,1,1]) */
    for (idx_t i = 0; i < 5; i++)
        for (idx_t j = 0; j < 5; j++)
            sparse_insert(A, i, j, (double)(i + 1));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    /* sigma[0] = ||u||*||v|| = sqrt(55)*sqrt(5) */
    double expected = sqrt(55.0) * sqrt(5.0);
    ASSERT_TRUE(fabs(svd.sigma[0] - expected) < 1e-6);
    for (idx_t i = 1; i < 5; i++)
        ASSERT_TRUE(svd.sigma[i] < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-1 wide matrix: m < n with zero-diagonal chase */
static void test_svd_rank1_wide(void) {
    SparseMatrix *A = sparse_create(3, 6);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: u=[1,2,3], v=[1,1,1,1,1,1] */
    for (idx_t i = 0; i < 3; i++)
        for (idx_t j = 0; j < 6; j++)
            sparse_insert(A, i, j, (double)(i + 1));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    /* sigma[0] = ||u||*||v|| = sqrt(14)*sqrt(6) */
    double expected = sqrt(14.0) * sqrt(6.0);
    printf("    SVD rank-1 wide: sigma[0]=%.4f (expected %.4f)\n", svd.sigma[0], expected);
    ASSERT_TRUE(fabs(svd.sigma[0] - expected) < 1e-6);
    for (idx_t i = 1; i < 3; i++)
        ASSERT_TRUE(svd.sigma[i] < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Near-singular matrix: diagonal entries approaching machine epsilon */
static void test_svd_near_singular(void) {
    SparseMatrix *A = sparse_create(4, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Diagonal with decreasing entries: 1, 1e-4, 1e-8, 1e-12 */
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 1, 1, 1e-4);
    sparse_insert(A, 2, 2, 1e-8);
    sparse_insert(A, 3, 3, 1e-12);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    /* Use relative tolerances: allow 1e-10 relative error per singular value */
    ASSERT_NEAR(svd.sigma[0], 1.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 1e-4, 1e-4 * 1e-10);
    ASSERT_NEAR(svd.sigma[2], 1e-8, 1e-8 * 1e-6);
    ASSERT_NEAR(svd.sigma[3], 1e-12, 1e-12 * 1e-2);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Multiple zero diagonals: bidiagonal with alternating zero/nonzero */
static void test_svd_multi_zero_diag(void) {
    /* Build a matrix whose bidiagonal has multiple near-zero diagonals.
     * Use a rank-2 matrix in 6×6: two outer products with gaps. */
    SparseMatrix *A = sparse_create(6, 6);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* A = diag(3, 0, 2, 0, 1, 0) — three zero singular values */
    sparse_insert(A, 0, 0, 3.0);
    sparse_insert(A, 2, 2, 2.0);
    sparse_insert(A, 4, 4, 1.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    ASSERT_NEAR(svd.sigma[0], 3.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 2.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 1.0, 1e-10);
    for (idx_t i = 3; i < 6; i++)
        ASSERT_TRUE(svd.sigma[i] < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Rank-deficient dense matrix: all rows are multiples of first two */
static void test_svd_rank2_dense(void) {
    SparseMatrix *A = sparse_create(5, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Row 0: [1, 2, 3, 4]
     * Row 1: [5, 6, 7, 8]
     * Row 2: [2, 4, 6, 8] = 2 * row 0
     * Row 3: [6, 8, 10, 12] = row 0 + row 1
     * Row 4: [3, 6, 9, 12] = 3 * row 0
     * Rank = 2 */
    double rows[5][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {2, 4, 6, 8}, {6, 8, 10, 12}, {3, 6, 9, 12}};
    for (idx_t i = 0; i < 5; i++)
        for (idx_t j = 0; j < 4; j++)
            sparse_insert(A, i, j, rows[i][j]);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1, .max_iter = 0, .tol = 0.0};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    printf("    SVD rank-2 dense: [%.4f, %.4f, %.4f, %.4f]\n", svd.sigma[0], svd.sigma[1],
           svd.sigma[2], svd.sigma[3]);
    /* Exactly two nonzero singular values */
    ASSERT_TRUE(svd.sigma[0] > 1.0);
    ASSERT_TRUE(svd.sigma[1] > 0.1);
    ASSERT_TRUE(svd.sigma[2] < 1e-10);
    ASSERT_TRUE(svd.sigma[3] < 1e-10);

    idx_t k = svd.k;
    /* Economy storage: U ld=5, Vt ld=k. */
    double max_err = tf_svd_reconstruction_max_error(A, &svd, 5, k);
    printf("    SVD rank-2 dense UV reconstruction error: %.2e\n", max_err);
    ASSERT_TRUE(max_err < 1e-8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SuiteSparse rank-deficient: zero some columns of nos4 */
static void test_svd_suitesparse_rank_deficient(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, "tests/data/suitesparse/nos4.mtx");
    if (lerr != SPARSE_OK || !A) {
        printf("    SKIP: nos4.mtx not found\n");
        return;
    }
    /* Zero columns 50-99 to create a rank-deficient matrix */
    SparseMatrix *B = sparse_create(sparse_rows(A), sparse_cols(A));
    ASSERT_NOT_NULL(B);
    if (!B) {
        sparse_free(A);
        return;
    }
    for (idx_t i = 0; i < sparse_rows(A); i++) {
        for (idx_t j = 0; j < 50; j++) {
            double val = sparse_get(A, i, j);
            if (val != 0.0)
                sparse_insert(B, i, j, val);
        }
    }
    sparse_free(A);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(B, NULL, &svd);
    ASSERT_EQ(err, SPARSE_OK);

    /* Count nonzero singular values */
    idx_t rank = 0;
    for (idx_t i = 0; i < svd.k; i++) {
        if (svd.sigma[i] > 1e-10 * svd.sigma[0])
            rank++;
    }
    printf("    nos4 rank-deficient (cols 0-49 only): rank=%d (of %d)\n", (int)rank, (int)svd.k);
    ASSERT_TRUE(rank <= 50);
    ASSERT_TRUE(rank > 0);
    /* SVD rank estimation should agree */
    idx_t svd_rank = 0;
    err = sparse_svd_rank(B, 0.0, &svd_rank);
    ASSERT_EQ(err, SPARSE_OK);
    printf("    sparse_svd_rank reports: %d\n", (int)svd_rank);
    ASSERT_TRUE(svd_rank <= 50);

    sparse_svd_free(&svd);
    sparse_free(B);
}

/* SVD descending order */
static void test_svd_descending(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 1, 1, 10.0);
    sparse_insert(A, 2, 2, 5.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_NEAR(svd.sigma[0], 10.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 1.0, 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * SVD edge cases (Sprint 8 Day 8)
 * ═══════════════════════════════════════════════════════════════════════ */

/* Zero bidiag superdiag: should deflate immediately */
static void test_bidiag_svd_zero_super(void) {
    double diag[] = {5.0, 3.0, 1.0};
    double super[] = {0.0, 0.0};
    ASSERT_ERR(bidiag_svd_iterate(diag, super, 3, NULL, 0, NULL, 0, 0, 0), SPARSE_OK);
    ASSERT_NEAR(diag[0], 5.0, 1e-14);
    ASSERT_NEAR(diag[1], 3.0, 1e-14);
    ASSERT_NEAR(diag[2], 1.0, 1e-14);
}

/* All-zero matrix */
static void test_svd_all_zero(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* empty — all zeros */

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    for (idx_t i = 0; i < svd.k; i++)
        ASSERT_NEAR(svd.sigma[i], 0.0, 1e-14);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Repeated singular values */
static void test_svd_repeated(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 5.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 2, 2, 5.0);

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    for (idx_t i = 0; i < 3; i++)
        ASSERT_NEAR(svd.sigma[i], 5.0, 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD on 1×1 */
static void test_svd_1x1(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, -7.0);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_NEAR(svd.sigma[0], 7.0, 1e-10);
    ASSERT_NOT_NULL(svd.U);
    ASSERT_NOT_NULL(svd.Vt);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD NULL inputs */
static void test_svd_null(void) {
    sparse_svd_t svd;
    ASSERT_ERR(sparse_svd_compute(NULL, NULL, &svd), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_svd_compute(NULL, NULL, NULL), SPARSE_ERR_NULL);
}

/* Larger diagonal: 20×20 */
static void test_svd_diag_20x20(void) {
    idx_t n = 20;
    SparseMatrix *A = sparse_create(n, n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < n; i++)
        sparse_insert(A, i, i, (double)(n - i));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    /* Descending: 20, 19, ..., 1 */
    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(svd.sigma[i], (double)(n - i), 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Full SVD driver tests (Sprint 8 Day 10)
 * ═══════════════════════════════════════════════════════════════════════ */

/* SVD on tall rectangular 10×5 */
static void test_svd_tall_10x5(void) {
    idx_t m = 10, nc = 5;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        for (idx_t j = 0; j < nc; j++)
            if (i == j)
                sparse_insert(A, i, j, (double)(5 - j));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, nc);
    /* Diagonal: sigma = [5, 4, 3, 2, 1] */
    ASSERT_NEAR(svd.sigma[0], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[4], 1.0, 1e-10);
    ASSERT_TRUE(svd.sigma[0] >= svd.sigma[1]);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD on wide rectangular 5×10 */
static void test_svd_wide_5x10(void) {
    idx_t m = 5, nc = 10;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < m; i++)
        sparse_insert(A, i, i, (double)(m - i));

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, m);
    ASSERT_NEAR(svd.sigma[0], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[4], 1.0, 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD on wide rectangular 5×10 with UV: reconstruction and orthogonality */
static void test_svd_wide_5x10_uv(void) {
    idx_t m = 5, nc = 10;
    SparseMatrix *A = sparse_create(m, nc);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    /* Non-diagonal wide matrix */
    sparse_insert(A, 0, 0, 2.0);
    sparse_insert(A, 0, 3, 1.0);
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 1, 4, -1.0);
    sparse_insert(A, 2, 2, -2.0);
    sparse_insert(A, 2, 5, 0.5);
    sparse_insert(A, 3, 6, 1.5);
    sparse_insert(A, 3, 8, 2.5);
    sparse_insert(A, 4, 7, -3.0);
    sparse_insert(A, 4, 9, 1.0);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    idx_t k = svd.k;
    ASSERT_EQ(k, m);
    ASSERT_NOT_NULL(svd.U);
    ASSERT_NOT_NULL(svd.Vt);
    if (!svd.U || !svd.Vt) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    /* U orthonormality: U^T * U ≈ I_k */
    for (idx_t p = 0; p < k; p++) {
        for (idx_t q = p; q < k; q++) {
            double dot = 0.0;
            for (idx_t i = 0; i < m; i++)
                dot += svd.U[(size_t)p * (size_t)m + (size_t)i] *
                       svd.U[(size_t)q * (size_t)m + (size_t)i];
            double expected = (p == q) ? 1.0 : 0.0;
            ASSERT_NEAR(dot, expected, 1e-10);
        }
    }

    /* Vt orthonormality: Vt * Vt^T ≈ I_k.
     * Vt is k×nc column-major: Vt[col * k + row] = Vt_matrix[row, col] */
    for (idx_t p = 0; p < k; p++) {
        for (idx_t q = p; q < k; q++) {
            double dot = 0.0;
            for (idx_t j = 0; j < nc; j++)
                dot += svd.Vt[(size_t)j * (size_t)k + (size_t)p] *
                       svd.Vt[(size_t)j * (size_t)k + (size_t)q];
            double expected = (p == q) ? 1.0 : 0.0;
            ASSERT_NEAR(dot, expected, 1e-10);
        }
    }

    /* Reconstruction: U * diag(sigma) * Vt ≈ A */
    double max_err = 0.0;
    for (idx_t i = 0; i < m; i++) {
        for (idx_t j = 0; j < nc; j++) {
            double val = 0.0;
            for (idx_t r = 0; r < k; r++)
                val += svd.U[(size_t)r * (size_t)m + (size_t)i] * svd.sigma[r] *
                       svd.Vt[(size_t)j * (size_t)k + (size_t)r];
            double e = fabs(val - sparse_get(A, i, j));
            if (e > max_err)
                max_err = e;
        }
    }
    printf("    wide 5x10 UV recon: ||U*S*Vt - A||_max = %.3e\n", max_err);
    ASSERT_TRUE(max_err < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD singular-values-only vs with-UV: same sigma */
static void test_svd_sigma_only_vs_uv(void) {
    SparseMatrix *A = sparse_create(4, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 4.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 1, 0, 1.0);
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 2, 2, 2.0);
    sparse_insert(A, 3, 3, 1.0);

    /* Sigma only */
    sparse_svd_t svd1;
    sparse_err_t err1 = sparse_svd_compute(A, NULL, &svd1);
    ASSERT_ERR(err1, SPARSE_OK);
    if (err1 != SPARSE_OK) {
        sparse_free(A);
        return;
    }
    ASSERT_TRUE(svd1.U == NULL);
    ASSERT_TRUE(svd1.Vt == NULL);

    /* With UV */
    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t svd2;
    sparse_err_t err2 = sparse_svd_compute(A, &opts, &svd2);
    ASSERT_ERR(err2, SPARSE_OK);
    if (err2 != SPARSE_OK) {
        sparse_svd_free(&svd1);
        sparse_free(A);
        return;
    }
    ASSERT_NOT_NULL(svd2.U);
    ASSERT_NOT_NULL(svd2.Vt);

    /* Same singular values */
    for (idx_t i = 0; i < svd1.k; i++)
        ASSERT_NEAR(svd1.sigma[i], svd2.sigma[i], 1e-10);

    printf("    sigma-only vs UV: sigma=[%.3f, %.3f, %.3f, %.3f]\n", svd1.sigma[0], svd1.sigma[1],
           svd1.sigma[2], svd1.sigma[3]);

    sparse_svd_free(&svd1);
    sparse_svd_free(&svd2);
    sparse_free(A);
}

/* SVD on nos4: singular values are positive, descending */
static void test_svd_nos4(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, SS_DIR "/nos4.mtx");
    ASSERT_ERR(lerr, SPARSE_OK);
    if (lerr != SPARSE_OK || !A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, 100);
    /* All positive */
    for (idx_t i = 0; i < svd.k; i++)
        ASSERT_TRUE(svd.sigma[i] >= 0.0);
    /* Descending */
    for (idx_t i = 1; i < svd.k; i++)
        ASSERT_TRUE(svd.sigma[i] <= svd.sigma[i - 1] + 1e-10);

    printf("    SVD nos4: sigma_max=%.3f, sigma_min=%.6f\n", svd.sigma[0], svd.sigma[99]);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD on west0067 */
static void test_svd_west0067(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, SS_DIR "/west0067.mtx");
    ASSERT_ERR(lerr, SPARSE_OK);
    if (lerr != SPARSE_OK || !A)
        return;

    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.k, 67);
    ASSERT_TRUE(svd.sigma[0] > 0.0);
    /* Descending */
    for (idx_t i = 1; i < svd.k; i++)
        ASSERT_TRUE(svd.sigma[i] <= svd.sigma[i - 1] + 1e-10);

    printf("    SVD west0067: sigma_max=%.3f, sigma_min=%.6e\n", svd.sigma[0], svd.sigma[66]);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD rank matches QR rank on rank-deficient matrix */
static void test_svd_rank_vs_qr(void) {
    SparseMatrix *A = tf_svd_make_rank_deficient_colpair_5x4();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* col1 = col0, col3 = col2 → rank 2 */

    /* SVD rank: count sigma > tol */
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, NULL, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    idx_t svd_rank = 0;
    double tol_svd = 1e-8 * svd.sigma[0];
    for (idx_t i = 0; i < svd.k; i++)
        if (svd.sigma[i] > tol_svd)
            svd_rank++;

    /* QR rank */
    sparse_qr_t qr;
    sparse_err_t qr_err = sparse_qr_factor(A, &qr);
    idx_t qr_rank = (qr_err == SPARSE_OK) ? qr.rank : -1;

    printf("    SVD rank=%d, QR rank=%d\n", (int)svd_rank, (int)qr_rank);
    ASSERT_EQ(svd_rank, qr_rank);

    if (qr_err == SPARSE_OK)
        sparse_qr_free(&qr);
    sparse_svd_free(&svd);
    sparse_free(A);
}

/* SVD NULL svd pointer with valid matrix */
static void test_svd_null_input(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 1, 1, 2.0);
    sparse_insert(A, 2, 2, 3.0);

    ASSERT_ERR(sparse_svd_compute(A, NULL, NULL), SPARSE_ERR_NULL);

    sparse_free(A);
}

static void test_svd_rejects_factored_matrix_reuse(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 5.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 1, 1, 4.0);
    sparse_insert(A, 1, 2, 1.0);
    sparse_insert(A, 2, 0, 1.0);
    sparse_insert(A, 2, 2, 3.0);

    SparseMatrix *LU = sparse_copy(A);
    ASSERT_NOT_NULL(LU);
    if (!LU) {
        sparse_free(A);
        return;
    }
    REQUIRE_OK(sparse_lu_factor(LU, SPARSE_PIVOT_PARTIAL, 1e-12));

    sparse_svd_t svd = {0};
    ASSERT_ERR(sparse_svd_compute(LU, NULL, &svd), SPARSE_ERR_BADARG);
    ASSERT_ERR(sparse_svd_partial(LU, 2, NULL, &svd), SPARSE_ERR_BADARG);

    REQUIRE_OK(sparse_svd_compute(A, NULL, &svd));
    ASSERT_EQ(svd.k, 3);

    sparse_svd_free(&svd);
    sparse_free(LU);
    sparse_free(A);
}

#include "test_svd_partial_helpers.h"

/* ═══════════════════════════════════════════════════════════════════════
 * SVD applications: rank, pseudoinverse, low-rank (Sprint 8 Day 13)
 * ═══════════════════════════════════════════════════════════════════════ */

/* SVD rank: full-rank diagonal */
static void test_svd_rank_full(void) { tf_svd_test_rank_full(); }

/* SVD rank: rank-deficient matrix */
static void test_svd_rank_deficient(void) { tf_svd_test_rank_deficient(); }

/* SVD rank: nearly singular (large condition number) */
static void test_svd_rank_nearly_singular(void) { tf_svd_test_rank_nearly_singular(); }

static void test_svd_rank_diagonal_threshold_fixture(void) {
    tf_svd_test_rank_diagonal_threshold_fixture();
}

static void test_svd_qr_rank_dependent_row_fixture(void) {
    tf_svd_test_qr_rank_dependent_row_fixture();
}

/* SVD rank: NULL inputs */
static void test_svd_rank_null(void) { tf_svd_test_rank_null(); }

/* Pseudoinverse: diagonal matrix */
static void test_pinv_diagonal(void) { tf_svd_test_pinv_diagonal(); }

/* Pseudoinverse: Moore-Penrose condition A * A^+ * A ≈ A */
static void test_pinv_moore_penrose(void) { tf_svd_test_pinv_moore_penrose(); }

/* Pseudoinverse: NULL inputs */
static void test_pinv_null(void) { tf_svd_test_pinv_null(); }

/* Pseudoinverse: rectangular tall matrix — verify A * A^+ * A ≈ A */
static void test_pinv_rectangular(void) { tf_svd_test_pinv_rectangular(); }

static void test_pinv_underdetermined_minnorm_solution(void) {
    tf_svd_test_pinv_underdetermined_minnorm_solution();
}

/* Low-rank approximation: rank-k of diagonal */
static void test_lowrank_diagonal(void) { tf_svd_test_lowrank_diagonal(); }

/* Low-rank: error matches theoretical bound */
static void test_lowrank_error_bound(void) { tf_svd_test_lowrank_error_bound(); }

/* Low-rank: NULL and bad args */
static void test_lowrank_errors(void) { tf_svd_test_lowrank_errors(); }

/* ═══════════════════════════════════════════════════════════════════════
 * Sparse low-rank output (Sprint 9 Day 6)
 * ═══════════════════════════════════════════════════════════════════════ */

/* Diagonal rank-k: exact entries preserved */
static int s228_lowrank_output_structure_is_valid(const SparseMatrix *matrix, idx_t rows,
                                                  idx_t cols, idx_t expected_nnz) {
    idx_t row_count = 0;
    idx_t col_count = 0;
    if (!matrix || matrix->rows != rows || matrix->cols != cols || matrix->nnz != expected_nnz ||
        matrix->factored || matrix->factor_state || matrix->reorder_perm)
        return 0;

    for (idx_t row = 0; row < rows; row++) {
        idx_t previous_col = -1;
        if (matrix->row_perm[row] != row || matrix->inv_row_perm[row] != row)
            return 0;
        for (const Node *node = matrix->row_headers[row]; node; node = node->right) {
            idx_t matching_column_nodes = 0;
            if (node->row != row || node->col <= previous_col || node->col < 0 ||
                node->col >= cols || node->value == 0.0 || !isfinite(node->value))
                return 0;
            for (const Node *column_node = matrix->col_headers[node->col]; column_node;
                 column_node = column_node->down) {
                if (column_node == node)
                    matching_column_nodes++;
            }
            if (matching_column_nodes != 1)
                return 0;
            previous_col = node->col;
            row_count++;
        }
    }

    for (idx_t col = 0; col < cols; col++) {
        idx_t previous_row = -1;
        if (matrix->col_perm[col] != col || matrix->inv_col_perm[col] != col)
            return 0;
        for (const Node *node = matrix->col_headers[col]; node; node = node->down) {
            if (node->col != col || node->row <= previous_row || node->row < 0 || node->row >= rows)
                return 0;
            previous_row = node->row;
            col_count++;
        }
    }

    return row_count == expected_nnz && col_count == expected_nnz;
}

static SparseMatrix *s228_run_explicit_lowrank_route(const SparseMatrix *A, idx_t rank_k,
                                                     double drop_tol, const char *route) {
    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    SparseMatrix *out = NULL;
    sparse_err_t err;
    int env_rc;

    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (!saved)
            return NULL;
        memcpy(saved, previous, saved_len);
    }

    env_rc = tf_setenv("SPARSE_SVD_LOWRANK_OUTER", route);
    ASSERT_EQ(env_rc, 0);
    if (env_rc != 0) {
        free(saved);
        return NULL;
    }

    err = sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &out);

    env_rc = saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                   : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER");
    free(saved);
    ASSERT_EQ(env_rc, 0);
    ASSERT_ERR(err, SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (err != SPARSE_OK) {
        sparse_free(out);
        return NULL;
    }
    return out;
}

static void s228_assert_diagonal_lowrank_fixture(const char *fixture_id, idx_t rows, idx_t cols,
                                                 const double *diag, idx_t diag_len, idx_t rank_k,
                                                 double drop_tol, idx_t expected_nnz) {
    static const char *routes[] = {"off", "on"};
    SparseMatrix *A = tf_svd_make_diag_matrix(rows, cols, diag, diag_len);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    idx_t input_nnz = 0;
    for (idx_t i = 0; i < diag_len; i++) {
        if (diag[i] != 0.0)
            input_nnz++;
    }
    ASSERT_EQ(sparse_nnz(A), input_nnz);

    for (size_t route_index = 0; route_index < sizeof(routes) / sizeof(routes[0]); route_index++) {
        const char *route = routes[route_index];
        SparseMatrix *out = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, route);
        if (!out)
            continue;

        long double residual_sq = 0.0L;
        long double reference_sq = 0.0L;
        double max_abs_error = 0.0;
        double sigma_0 = diag[0];
        double cell_tol = 64.0 * DBL_EPSILON * fabs(sigma_0);

        ASSERT_EQ(sparse_rows(out), rows);
        ASSERT_EQ(sparse_cols(out), cols);
        ASSERT_EQ(sparse_nnz(out), expected_nnz);
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, rows, cols, expected_nnz));

        for (idx_t row = 0; row < rows; row++) {
            for (idx_t col = 0; col < cols; col++) {
                double expected = 0.0;
                if (row == col && row < rank_k && row < diag_len && fabs(diag[row]) >= drop_tol)
                    expected = diag[row];
                double actual = sparse_get(out, row, col);
                double abs_error = fabs(actual - expected);
                ASSERT_TRUE(abs_error <= cell_tol);
                if (abs_error > max_abs_error)
                    max_abs_error = abs_error;
                residual_sq += (long double)(actual - expected) * (long double)(actual - expected);
                reference_sq += (long double)expected * (long double)expected;
            }
        }

        long double rel_frobenius =
            reference_sq > 0.0L ? sqrtl(residual_sq / reference_sq) : sqrtl(residual_sq);
        ASSERT_TRUE(rel_frobenius <= 1e-12L);
        printf("    s228 %s route=%s: nnz=%d max_abs=%.3e rel_frob=%.3Le\n", fixture_id, route,
               (int)sparse_nnz(out), max_abs_error, rel_frobenius);

        sparse_free(out);
        ASSERT_EQ(sparse_nnz(A), input_nnz);
        for (idx_t row = 0; row < rows; row++) {
            for (idx_t col = 0; col < cols; col++) {
                double expected = row == col && row < diag_len ? diag[row] : 0.0;
                ASSERT_TRUE(sparse_get(A, row, col) == expected);
            }
        }
    }

    sparse_free(A);
}

static SparseMatrix *s228_make_dense_fixture(idx_t rows, idx_t cols, const double *values) {
    SparseMatrix *A = sparse_create(rows, cols);
    ASSERT_NOT_NULL(A);
    if (!A)
        return NULL;

    for (idx_t row = 0; row < rows; row++) {
        for (idx_t col = 0; col < cols; col++) {
            double value = values[(size_t)row * (size_t)cols + (size_t)col];
            if (value != 0.0)
                ASSERT_ERR(sparse_insert(A, row, col, value), SPARSE_OK);
        }
    }
    return A;
}

static void s228_assert_dense_expected_fixture(const char *fixture_id, SparseMatrix *A,
                                               const double *input_values, const double *expected,
                                               idx_t rank_k, double drop_tol, idx_t expected_nnz,
                                               double oracle_scale) {
    static const char *routes[] = {"off", "on"};
    const idx_t rows = sparse_rows(A);
    const idx_t cols = sparse_cols(A);
    const idx_t input_nnz = sparse_nnz(A);
    const double cell_tol = 64.0 * DBL_EPSILON * oracle_scale;

    for (size_t route_index = 0; route_index < sizeof(routes) / sizeof(routes[0]); route_index++) {
        const char *route = routes[route_index];
        SparseMatrix *out = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, route);
        if (!out)
            continue;

        long double residual_sq = 0.0L;
        long double reference_sq = 0.0L;
        double max_abs_error = 0.0;

        ASSERT_EQ(sparse_rows(out), rows);
        ASSERT_EQ(sparse_cols(out), cols);
        ASSERT_EQ(sparse_nnz(out), expected_nnz);
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, rows, cols, expected_nnz));

        for (idx_t row = 0; row < rows; row++) {
            for (idx_t col = 0; col < cols; col++) {
                size_t offset = (size_t)row * (size_t)cols + (size_t)col;
                double actual = sparse_get(out, row, col);
                double abs_error = fabs(actual - expected[offset]);
                ASSERT_TRUE(abs_error <= cell_tol);
                if (abs_error > max_abs_error)
                    max_abs_error = abs_error;
                residual_sq += (long double)(actual - expected[offset]) *
                               (long double)(actual - expected[offset]);
                reference_sq += (long double)expected[offset] * (long double)expected[offset];
            }
        }

        long double rel_frobenius =
            reference_sq > 0.0L ? sqrtl(residual_sq / reference_sq) : sqrtl(residual_sq);
        ASSERT_TRUE(rel_frobenius <= 1e-12L);
        printf("    s228 %s route=%s: nnz=%d max_abs=%.3e rel_frob=%.3Le\n", fixture_id, route,
               (int)sparse_nnz(out), max_abs_error, rel_frobenius);

        sparse_free(out);
        ASSERT_EQ(sparse_nnz(A), input_nnz);
        for (idx_t row = 0; row < rows; row++) {
            for (idx_t col = 0; col < cols; col++) {
                size_t offset = (size_t)row * (size_t)cols + (size_t)col;
                ASSERT_TRUE(sparse_get(A, row, col) == input_values[offset]);
            }
        }
    }
}

static void test_s228_lowrank_differential_square_core(void) {
    double diag[32] = {10.0, 5.0, 1.0, 0.1};
    s228_assert_diagonal_lowrank_fixture("diag-square-32-r1", 32, 32, diag, 32, 1, 1e-8, 1);
    s228_assert_diagonal_lowrank_fixture("diag-square-32-r4", 32, 32, diag, 32, 4, 1e-8, 4);
    s228_assert_diagonal_lowrank_fixture("diag-square-32-r32", 32, 32, diag, 32, 32, 1e-8, 4);
}

static void test_s228_lowrank_differential_tall_core(void) {
    const double diag[5] = {8.0, 4.0, 2.0, 1.0, 0.0};
    s228_assert_diagonal_lowrank_fixture("diag-tall-9x5-r1", 9, 5, diag, 5, 1, 0.0, 1);
    s228_assert_diagonal_lowrank_fixture("diag-tall-9x5-r3", 9, 5, diag, 5, 3, 0.0, 3);
    s228_assert_diagonal_lowrank_fixture("diag-tall-9x5-r5", 9, 5, diag, 5, 5, 0.0, 4);
}

static void test_s228_lowrank_differential_wide_core(void) {
    const double diag[5] = {8.0, 4.0, 2.0, 1.0, 0.0};
    s228_assert_diagonal_lowrank_fixture("diag-wide-5x9-r1", 5, 9, diag, 5, 1, 1e-12, 1);
    s228_assert_diagonal_lowrank_fixture("diag-wide-5x9-r3", 5, 9, diag, 5, 3, 1e-12, 3);
    s228_assert_diagonal_lowrank_fixture("diag-wide-5x9-r5", 5, 9, diag, 5, 5, 1e-12, 4);
}

static void test_s228_lowrank_degenerate_zero_and_empty_pattern(void) {
    const double expected[24] = {0.0};
    SparseMatrix *all_zero = s228_make_dense_fixture(6, 4, expected);
    SparseMatrix *empty_pattern = sparse_create(6, 4);
    ASSERT_NOT_NULL(empty_pattern);

    if (all_zero) {
        s228_assert_dense_expected_fixture("zero-6x4-r2", all_zero, expected, expected, 2, 0.0, 0,
                                           0.0);
        sparse_free(all_zero);
    }
    if (empty_pattern) {
        s228_assert_dense_expected_fixture("empty-pattern-6x4-r2", empty_pattern, expected,
                                           expected, 2, 1e-12, 0, 0.0);
        sparse_free(empty_pattern);
    }
}

static void test_s228_lowrank_clustered_and_rank_deficient(void) {
    const double clustered[6] = {8.0, 8.0 * (1.0 - 0x1p-40), 4.0, 4.0 * (1.0 - 0x1p-40), 1.0, 0.5};
    double dependent[24] = {0.0};

    s228_assert_diagonal_lowrank_fixture("clustered-diag-6-r4", 6, 6, clustered, 6, 4, 0.0, 4);

    for (idx_t row = 0; row < 6; row++) {
        double c0 = (double)(row + 1);
        double c2 = (row % 2 == 0) ? 1.0 : -1.0;
        dependent[(size_t)row * 4] = c0;
        dependent[(size_t)row * 4 + 1] = 2.0 * c0;
        dependent[(size_t)row * 4 + 2] = c2;
        dependent[(size_t)row * 4 + 3] = c0 + c2;
    }

    SparseMatrix *A = s228_make_dense_fixture(6, 4, dependent);
    if (A) {
        s228_assert_dense_expected_fixture("rankdef-6x4-r2", A, dependent, dependent, 2, 1e-12, 24,
                                           14.0);
        sparse_free(A);
    }
}

static void test_s228_lowrank_drop_threshold_ulp_boundary(void) {
    const double threshold = 0.5;
    const double diag[4] = {1.0, nextafter(threshold, INFINITY), threshold,
                            nextafter(threshold, 0.0)};
    s228_assert_diagonal_lowrank_fixture("threshold-ulp-diag-4-r4", 4, 4, diag, 4, 4, threshold, 3);
}

static void test_s228_lowrank_signed_cancellation_and_large_scale(void) {
    double ordinary[16] = {0.0};
    double large[16] = {0.0};
    const double ordinary_value = 4.0;
    const double large_value = 0x1p499;

    for (idx_t row = 0; row < 4; row++) {
        for (idx_t col = 0; col < 4; col++) {
            int same_sign_block = ((row % 2) == 0) == (col < 2);
            if (same_sign_block) {
                ordinary[(size_t)row * 4 + (size_t)col] = ordinary_value;
                large[(size_t)row * 4 + (size_t)col] = large_value;
            }
        }
    }

    SparseMatrix *ordinary_A = s228_make_dense_fixture(4, 4, ordinary);
    SparseMatrix *large_A = s228_make_dense_fixture(4, 4, large);
    if (ordinary_A) {
        s228_assert_dense_expected_fixture("hadamard-cancel-4-r2", ordinary_A, ordinary, ordinary,
                                           2, 0x1p-40, 8, 8.0);
        sparse_free(ordinary_A);
    }
    if (large_A) {
        s228_assert_dense_expected_fixture("hadamard-cancel-large-4-r2", large_A, large, large, 2,
                                           0x1p450, 8, 0x1p500);
        sparse_free(large_A);
    }
}

static void test_s228_lowrank_tiny_finite_scale(void) {
    const double diag[4] = {0x1p-900, 0x1p-901, 0x1p-902, 0.0};
    s228_assert_diagonal_lowrank_fixture("tiny-diag-4-r2", 4, 4, diag, 4, 2, 0.0, 2);
}

typedef struct {
    const char *fixture_id;
    uint64_t seed;
    idx_t rows;
    idx_t cols;
    idx_t rank_k;
    unsigned density_percent;
    double drop_tol;
} s228_random_fixture_t;

static uint64_t s228_prng_next(uint64_t *state) {
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * UINT64_C(2685821657736338717);
}

static void s228_fill_seeded_matrix(const s228_random_fixture_t *fixture, double *values) {
    uint64_t state = fixture->seed;
    size_t count = (size_t)fixture->rows * (size_t)fixture->cols;

    for (size_t offset = 0; offset < count; offset++) {
        uint64_t draw = s228_prng_next(&state);
        if ((unsigned)(draw % 100U) >= fixture->density_percent) {
            values[offset] = 0.0;
            continue;
        }
        int magnitude = (int)((draw >> 8) % 8U) + 1;
        values[offset] = ((draw >> 16) & 1U) ? (double)magnitude : -(double)magnitude;
    }

    /* Pin a nonzero diagonal so every bounded fixture has a stable nonempty
     * factorization independent of the density draws. */
    idx_t diagonal = fixture->rows < fixture->cols ? fixture->rows : fixture->cols;
    for (idx_t i = 0; i < diagonal; i++)
        values[(size_t)i * (size_t)fixture->cols + (size_t)i] += (double)(i + 2);
}

static void s228_run_seeded_factor_oracle(const s228_random_fixture_t *fixture) {
    size_t count = (size_t)fixture->rows * (size_t)fixture->cols;
    double *input = calloc(count, sizeof(*input));
    double *expected = calloc(count, sizeof(*expected));
    ASSERT_NOT_NULL(input);
    ASSERT_NOT_NULL(expected);
    if (!input || !expected) {
        free(input);
        free(expected);
        return;
    }

    s228_fill_seeded_matrix(fixture, input);
    SparseMatrix *A = s228_make_dense_fixture(fixture->rows, fixture->cols, input);
    if (!A) {
        free(input);
        free(expected);
        return;
    }

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        free(input);
        free(expected);
        return;
    }

    double effective_drop = fixture->drop_tol;
    if (effective_drop <= 0.0)
        effective_drop = DBL_EPSILON * svd.sigma[0];
    double oracle_scale = svd.sigma[0];
    idx_t expected_nnz = 0;

    for (idx_t row = 0; row < fixture->rows; row++) {
        for (idx_t col = 0; col < fixture->cols; col++) {
            long double reference = 0.0L;
            long double sum_abs_terms = 0.0L;
            for (idx_t s = 0; s < fixture->rank_k; s++) {
                long double term =
                    (long double)svd.sigma[s] *
                    (long double)svd.U[(size_t)s * (size_t)fixture->rows + (size_t)row] *
                    (long double)svd.Vt[(size_t)col * (size_t)svd.k + (size_t)s];
                reference += term;
                sum_abs_terms += fabsl(term);
            }

            long double local_scale = fmaxl((long double)svd.sigma[0], sum_abs_terms);
            long double cell_tol = 64.0L * (long double)DBL_EPSILON * local_scale;
            long double magnitude = fabsl(reference);
            ASSERT_TRUE(fabsl(magnitude - (long double)effective_drop) > cell_tol);
            if (magnitude > (long double)effective_drop + cell_tol) {
                expected[(size_t)row * (size_t)fixture->cols + (size_t)col] = (double)reference;
                expected_nnz++;
            }
            if ((double)sum_abs_terms > oracle_scale)
                oracle_scale = (double)sum_abs_terms;
        }
    }

    sparse_svd_free(&svd);
    ASSERT_TRUE(expected_nnz > 0);
    ASSERT_TRUE(expected_nnz < (idx_t)count);
    printf("    s228 random replay %s seed=0x%016llx density=%u%% expected_nnz=%d\n",
           fixture->fixture_id, (unsigned long long)fixture->seed, fixture->density_percent,
           (int)expected_nnz);
    s228_assert_dense_expected_fixture(fixture->fixture_id, A, input, expected, fixture->rank_k,
                                       fixture->drop_tol, expected_nnz, oracle_scale);

    sparse_free(A);
    free(input);
    free(expected);
}

static void test_s228_lowrank_seeded_differential_replay(void) {
    static const s228_random_fixture_t fixtures[] = {
        {"seeded-square-5-r1", UINT64_C(0x22800001), 5, 5, 1, 40, 0.2},
        {"seeded-tall-7x4-r3", UINT64_C(0x22800002), 7, 4, 3, 65, 1e-8},
        {"seeded-wide-4x7-r4", UINT64_C(0x22800003), 4, 7, 4, 85, 0.05},
        {"seeded-sparse-6-r2", UINT64_C(0x22800004), 6, 6, 2, 25, 0.5},
    };

    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++)
        s228_run_seeded_factor_oracle(&fixtures[i]);
}

static void test_s228_outer_checked_dimensions_and_arguments(void) {
    double sigma[] = {1.0, 0.5};
    double U[] = {1.0, 0.0, 0.0, 1.0};
    double Vt[] = {1.0, 0.0, 0.0, 1.0};
    sparse_svd_t svd = {.sigma = sigma, .U = U, .Vt = Vt, .m = 2, .n = 2, .k = 2, .economy = 1};
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;

    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 2, 2, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_svd_lowrank_outer_product(NULL, 2, 0.0, 2, 2, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 0, 0.0, 2, 2, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, NAN, 2, 2, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, INFINITY, 2, 2, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    sparse_svd_t missing_factor = svd;
    missing_factor.Vt = NULL;
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&missing_factor, 2, 0.0, 2, 2, &out),
               SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    /* Extent validation must reject impossible factor byte counts before
     * touching the synthetic one-element factor pointers or allocating an
     * output shell. This is deterministic for both 32- and 64-bit idx_t. */
    double one = 1.0;
    sparse_svd_t oversized = {.sigma = &one,
                              .U = &one,
                              .Vt = &one,
                              .m = IDX_MAX,
                              .n = IDX_MAX,
                              .k = IDX_MAX,
                              .economy = 1};
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&oversized, 1, 0.0, IDX_MAX, IDX_MAX, &out),
               SPARSE_ERR_ALLOC);
    ASSERT_NULL(out);
}

static void test_s228_outer_numeric_failure_destroys_partial_output(void) {
    double sigma[] = {1.0, 1.0};
    double U[] = {1.0, 0.0, 0.0, INFINITY};
    double Vt[] = {1.0, 0.0, 0.0, 1.0};
    sparse_svd_t svd = {.sigma = sigma, .U = U, .Vt = Vt, .m = 2, .n = 2, .k = 2, .economy = 1};
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;

    double nonfinite_sigma[] = {NAN, 1.0};
    sparse_svd_t nonfinite_svd = svd;
    nonfinite_svd.sigma = nonfinite_sigma;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&nonfinite_svd, 2, 0.0, 2, 2, &out),
               SPARSE_ERR_NUMERIC);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;

    /* (0,0) is inserted before the non-finite U value is reached at row 1.
     * Failure must destroy that partial matrix and publish no output. */
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 2, 2, &out), SPARSE_ERR_NUMERIC);
    ASSERT_NULL(out);

    /* A successful retry proves the failed call did not retain or corrupt
     * factor state. */
    U[3] = 1.0;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 2, 2, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_EQ(sparse_nnz(out), 2);
        ASSERT_NEAR(sparse_get(out, 0, 0), 1.0, 0.0);
        ASSERT_NEAR(sparse_get(out, 1, 1), 1.0, 0.0);
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 2, 2, 2));
        sparse_free(out);
    }
}

static void test_s228_outer_numeric_product_and_sum_overflow(void) {
    double sigma[] = {DBL_MAX, DBL_MAX};
    double U[] = {2.0, 1.0};
    double Vt[] = {1.0, 1.0};
    sparse_svd_t svd = {.sigma = sigma, .U = U, .Vt = Vt, .m = 1, .n = 1, .k = 1, .economy = 1};
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;

    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 1, 0.0, 1, 1, &out), SPARSE_ERR_NUMERIC);
    ASSERT_NULL(out);

    /* Reuse a large finite singular value to reach product overflow in a
     * later output cell after the first cell has already been inserted. */
    sigma[0] = 0.75 * DBL_MAX;
    sigma[1] = 0.75 * DBL_MAX;
    U[0] = 1.0;
    U[1] = 1.0;
    svd.m = 1;
    svd.n = 2;
    svd.k = 1;
    /* Use a 1x2 economy factorization and make the second output cell's
     * product overflow independently. */
    Vt[0] = 1.0;
    Vt[1] = 2.0;
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 1, 0.0, 1, 2, &out), SPARSE_ERR_NUMERIC);
    ASSERT_NULL(out);

    /* A 2x2 rank-two view reaches accumulation overflow in (0,0), with
     * each scaled term still finite. */
    double sum_sigma[] = {0.75 * DBL_MAX, 0.75 * DBL_MAX};
    double sum_U[] = {1.0, 0.0, 1.0, 0.0};
    double sum_Vt[] = {1.0, 1.0, 0.0, 0.0};
    sparse_svd_t sum_svd = {
        .sigma = sum_sigma, .U = sum_U, .Vt = sum_Vt, .m = 2, .n = 2, .k = 2, .economy = 1};
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&sum_svd, 2, 0.0, 2, 2, &out), SPARSE_ERR_NUMERIC);
    ASSERT_NULL(out);
}

static void test_s228_lowrank_default_route_and_dense_compatibility(void) {
    const double diag[] = {8.0, 4.0, 2.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(4, 4, diag, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    SparseMatrix *default_out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 3, 0.0, &default_out), SPARSE_OK);
    SparseMatrix *outer_out = s228_run_explicit_lowrank_route(A, 3, 0.0, "on");
    SparseMatrix *dense_out = s228_run_explicit_lowrank_route(A, 3, 0.0, "off");

    ASSERT_NOT_NULL(default_out);
    ASSERT_NOT_NULL(outer_out);
    ASSERT_NOT_NULL(dense_out);
    if (default_out && outer_out && dense_out) {
        ASSERT_EQ(sparse_nnz(default_out), 3);
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(default_out, 4, 4, 3));
        ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(default_out, outer_out, 4, 4), 0.0,
                    0.0);
        ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(default_out, dense_out, 4, 4), 0.0,
                    0.0);
    }

    sparse_free(default_out);
    sparse_free(outer_out);
    sparse_free(dense_out);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_lowrank_selector_validation_and_precedence(void) {
    static const char *invalid_values[] = {"", "ON", "Off", " on", "on ", "outer", "0"};
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 2.0), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 1, 1, 1.0), SPARSE_OK);

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    size_t first_invalid = 0;
#ifdef _WIN32
    /* The Windows environment API represents an empty value by removing the
     * variable, which is the documented default-selector state. */
    first_invalid = 1;
#endif
    for (size_t i = first_invalid; i < sizeof(invalid_values) / sizeof(invalid_values[0]); i++) {
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", invalid_values[i]), 0);
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
    }

    /* Tolerance validation precedes selector parsing, while selector parsing
     * precedes matrix-data validation and the all-zero SVD shortcut. */
    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "invalid"), 0);
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, NAN, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, INFINITY, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    SparseMatrix *zero = sparse_create(2, 2);
    ASSERT_NOT_NULL(zero);
    if (zero) {
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(zero, 1, 0.0, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
        sparse_free(zero);
    }

    SparseMatrix *nonfinite = sparse_create(2, 2);
    ASSERT_NOT_NULL(nonfinite);
    if (nonfinite) {
        ASSERT_ERR(sparse_insert(nonfinite, 0, 0, NAN), SPARSE_OK);
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(nonfinite, 1, 0.0, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "on"), 0);
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(nonfinite, 1, 0.0, &out), SPARSE_ERR_NUMERIC);
        ASSERT_NULL(out);
        sparse_free(nonfinite);
    }

    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_lowrank_selector_environment_isolation(void) {
    const double diag[] = {3.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(2, 2, diag, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "off"), 0);
    SparseMatrix *out = s228_run_explicit_lowrank_route(A, 1, 0.0, "on");
    sparse_free(out);
    ASSERT_TRUE(getenv("SPARSE_SVD_LOWRANK_OUTER") != NULL);
    ASSERT_TRUE(strcmp(getenv("SPARSE_SVD_LOWRANK_OUTER"), "off") == 0);

    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "sticky-invalid"), 0);
    out = s228_run_explicit_lowrank_route(A, 1, 0.0, "off");
    sparse_free(out);
    ASSERT_TRUE(getenv("SPARSE_SVD_LOWRANK_OUTER") != NULL);
    ASSERT_TRUE(strcmp(getenv("SPARSE_SVD_LOWRANK_OUTER"), "sticky-invalid") == 0);

    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_lowrank_repeated_selector_sequence(void) {
    const double diag[] = {6.0, 3.0, 1.0};
    static const char *sequence[] = {"on", "off", "on", "off", "on"};
    SparseMatrix *A = tf_svd_make_diag_matrix(3, 3, diag, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    SparseMatrix *baseline = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &baseline), SPARSE_OK);
    ASSERT_NOT_NULL(baseline);

    for (size_t i = 0; i < sizeof(sequence) / sizeof(sequence[0]); i++) {
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", sequence[i]), 0);
        SparseMatrix *out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (baseline && out)
            ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, 3, 3), 0.0, 0.0);
        sparse_free(out);
    }

    for (int repeat = 0; repeat < 2; repeat++) {
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "invalid-repeat"), 0);
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
    }

    sparse_free(baseline);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_outer_reconstruction_allocation_failure_boundary(void) {
    static const char *site_names[] = {
        "matrix shell", "row headers",        "column headers", "row permutation",
        "inverse row",  "column permutation", "inverse column", "first node slab",
    };
    double sigma[] = {4.0, 2.0, 1.0};
    double U[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double Vt[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double sigma_expected[] = {4.0, 2.0, 1.0};
    const double U_expected[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double Vt_expected[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    sparse_svd_t svd = {.sigma = sigma, .U = U, .Vt = Vt, .m = 3, .n = 3, .k = 3, .economy = 1};

    for (long fail_index = 0; fail_index < (long)(sizeof(site_names) / sizeof(site_names[0]));
         fail_index++) {
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        sparse_alloc_test_reset();
        sparse_alloc_test_fail_after(fail_index);
        sparse_err_t err = sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 3, 3, &out);
        sparse_alloc_test_reset();

        printf("    s228 reconstruction allocation site %ld: %s\n", fail_index,
               site_names[fail_index]);
        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        ASSERT_NULL(out);
        ASSERT_TRUE(memcmp(sigma, sigma_expected, sizeof(sigma)) == 0);
        ASSERT_TRUE(memcmp(U, U_expected, sizeof(U)) == 0);
        ASSERT_TRUE(memcmp(Vt, Vt_expected, sizeof(Vt)) == 0);
    }

    /* One index beyond the last reachable allocation is the first successful
     * completion boundary for this two-node output fixture. */
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
    sparse_alloc_test_fail_after((long)(sizeof(site_names) / sizeof(site_names[0])));
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 3, 3, &out), SPARSE_OK);
    sparse_alloc_test_reset();
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_EQ(sparse_nnz(out), 2);
        ASSERT_NEAR(sparse_get(out, 0, 0), 4.0, 0.0);
        ASSERT_NEAR(sparse_get(out, 1, 1), 2.0, 0.0);
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 3, 3, 2));
        sparse_free(out);
    }

    /* A clean retry after the complete failure sweep must remain identical. */
    out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_outer_product(&svd, 2, 0.0, 3, 3, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_EQ(sparse_nnz(out), 2);
        sparse_free(out);
    }
    sparse_alloc_test_reset();
}

static void s228_assert_input_unchanged(const SparseMatrix *A, const double *expected, idx_t rows,
                                        idx_t cols, idx_t expected_nnz) {
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_EQ(sparse_rows(A), rows);
    ASSERT_EQ(sparse_cols(A), cols);
    ASSERT_EQ(sparse_nnz(A), expected_nnz);
    for (idx_t row = 0; row < rows; row++)
        for (idx_t col = 0; col < cols; col++)
            ASSERT_NEAR(sparse_get(A, row, col), expected[(size_t)row * (size_t)cols + (size_t)col],
                        0.0);
}

static long s228_sweep_public_lowrank_allocations(const char *label, const SparseMatrix *A,
                                                  const double *expected_input, idx_t rows,
                                                  idx_t cols, idx_t expected_input_nnz,
                                                  idx_t rank_k, double drop_tol) {
    enum { S228_MAX_ALLOCATION_SITES = 512 };
    SparseMatrix *baseline = NULL;
    sparse_alloc_test_reset();
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &baseline), SPARSE_OK);
    ASSERT_NOT_NULL(baseline);
    if (!baseline)
        return -1;

    long first_success = -1;
    for (long fail_index = 0; fail_index < S228_MAX_ALLOCATION_SITES; fail_index++) {
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        sparse_alloc_test_fail_after(fail_index);
        sparse_err_t err = sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &out);
        sparse_alloc_test_reset();

        s228_assert_input_unchanged(A, expected_input, rows, cols, expected_input_nnz);
        if (err == SPARSE_OK) {
            first_success = fail_index;
            ASSERT_NOT_NULL(out);
            if (out) {
                ASSERT_TRUE(
                    s228_lowrank_output_structure_is_valid(out, rows, cols, sparse_nnz(baseline)));
                ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, rows, cols), 0.0,
                            0.0);
                sparse_free(out);
            }
            break;
        }

        ASSERT_ERR(err, SPARSE_ERR_ALLOC);
        ASSERT_NULL(out);
        if (err != SPARSE_ERR_ALLOC)
            break;
    }

    ASSERT_TRUE(first_success > 0);
    printf("    s228 %s allocation sites: %ld (first success index)\n", label, first_success);

    if (first_success > 0) {
        /* One index beyond the last reachable allocation must also complete;
         * this catches an accidentally omitted late allocation boundary. */
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        sparse_alloc_test_fail_after(first_success + 1);
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &out), SPARSE_OK);
        sparse_alloc_test_reset();
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, rows, cols), 0.0,
                        0.0);
            sparse_free(out);
        }

        /* A clean retry after every injected failure must retain no allocator,
         * factor, matrix-node, or output ownership state. */
        out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, rows, cols), 0.0,
                        0.0);
            sparse_free(out);
        }
    }

    s228_assert_input_unchanged(A, expected_input, rows, cols, expected_input_nnz);
    sparse_free(baseline);
    sparse_alloc_test_reset();
    return first_success;
}

static void test_s228_public_lowrank_exhaustive_allocation_sweeps(void) {
    static const double square_values[] = {6.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0};
    static const double wide_values[] = {5.0, 0.0, 1.0, 0.0, 2.0, -1.0};
    static const double zero_values[] = {0.0, 0.0, 0.0, 0.0};
    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved)
        return;

    SparseMatrix *square = sparse_create(3, 3);
    SparseMatrix *wide = sparse_create(2, 3);
    SparseMatrix *zero = sparse_create(2, 2);
    ASSERT_NOT_NULL(square);
    ASSERT_NOT_NULL(wide);
    ASSERT_NOT_NULL(zero);
    if (!square || !wide || !zero)
        goto cleanup;

    for (idx_t row = 0; row < 3; row++)
        for (idx_t col = 0; col < 3; col++)
            if (square_values[(size_t)row * 3u + (size_t)col] != 0.0)
                ASSERT_ERR(
                    sparse_insert(square, row, col, square_values[(size_t)row * 3u + (size_t)col]),
                    SPARSE_OK);
    for (idx_t row = 0; row < 2; row++)
        for (idx_t col = 0; col < 3; col++)
            if (wide_values[(size_t)row * 3u + (size_t)col] != 0.0)
                ASSERT_ERR(
                    sparse_insert(wide, row, col, wide_values[(size_t)row * 3u + (size_t)col]),
                    SPARSE_OK);

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    ASSERT_TRUE(s228_sweep_public_lowrank_allocations("default-square", square, square_values, 3, 3,
                                                      3, 2, 0.0) > 0);
    ASSERT_TRUE(s228_sweep_public_lowrank_allocations("default-wide", wide, wide_values, 2, 3, 4, 2,
                                                      0.0) > 0);
    ASSERT_TRUE(s228_sweep_public_lowrank_allocations("default-zero", zero, zero_values, 2, 2, 0, 1,
                                                      0.0) > 0);

    /* Retained exact-off compatibility remains injectable as well, including
     * its dense accumulator and sparse output slab. */
    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "off"), 0);
    ASSERT_TRUE(s228_sweep_public_lowrank_allocations("compatibility-square", square, square_values,
                                                      3, 3, 3, 2, 0.0) > 0);

cleanup:
    sparse_alloc_test_reset();
    sparse_free(square);
    sparse_free(wide);
    sparse_free(zero);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
}

static void test_s228_public_lowrank_numeric_and_argument_failure_corpus(void) {
    const double diagonal[] = {4.0, 1.0};
    const double expected_input[] = {4.0, 0.0, 0.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(2, 2, diagonal, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }
    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);

    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 0, 0.0, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 3, 0.0, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    /* Frozen semantics: every finite tolerance <= 0 selects the default
     * threshold, whereas non-finite tolerances fail before decomposition. */
    out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, -1.0, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    sparse_free(out);
    static const double invalid_tolerances[] = {NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof(invalid_tolerances) / sizeof(invalid_tolerances[0]); i++) {
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, invalid_tolerances[i], &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);
    }

    SparseMatrix *nonfinite = sparse_create(2, 2);
    ASSERT_NOT_NULL(nonfinite);
    if (nonfinite) {
        ASSERT_ERR(sparse_insert(nonfinite, 0, 0, INFINITY), SPARSE_OK);
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(nonfinite, 1, 0.0, &out), SPARSE_ERR_NUMERIC);
        ASSERT_NULL(out);
        sparse_free(nonfinite);
    }

    s228_assert_input_unchanged(A, expected_input, 2, 2, 2);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_public_lowrank_nonfinite_computed_factors_fail_both_routes(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, -1e-160), SPARSE_OK);

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    static const char *routes[] = {"on", "off"};
    for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); i++) {
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", routes[i]), 0);
        SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_ERR_NUMERIC);
        ASSERT_NULL(out);
    }

    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_lowrank_mixed_route_failure_lifecycle(void) {
    const double diagonal[] = {6.0, 3.0, 1.0};
    const double expected_input[] = {6.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(3, 3, diagonal, 3);
    SparseMatrix *zero = sparse_create(3, 3);
    SparseMatrix *nonfinite = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    ASSERT_NOT_NULL(zero);
    ASSERT_NOT_NULL(nonfinite);
    if (!A || !zero || !nonfinite)
        goto cleanup_matrices;
    ASSERT_ERR(sparse_insert(nonfinite, 0, 0, INFINITY), SPARSE_OK);

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved)
        goto cleanup_matrices;

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    SparseMatrix *baseline = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &baseline), SPARSE_OK);
    ASSERT_NOT_NULL(baseline);
    if (!baseline)
        goto cleanup_environment;

    for (int cycle = 0; cycle < 2; cycle++) {
        /* Repeated default calls must remain independent after the caller
         * destroys each prior result. */
        ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
        SparseMatrix *out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 3, 3, 2));
            ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, 3, 3), 0.0, 0.0);
            sparse_free(out);
        }

        /* A malformed selector cannot leak its status or output into the
         * following valid compatibility call. */
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "invalid-mixed"), 0);
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_ERR_BADARG);
        ASSERT_NULL(out);

        /* The failure injector is one-shot. A call immediately after the
         * injected failure, without an intervening allocator reset, proves
         * that no stale fail index or partial result remains. */
        ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", cycle == 0 ? "on" : "off"), 0);
        sparse_alloc_test_fail_after(0);
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_ERR_ALLOC);
        ASSERT_NULL(out);
        out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(baseline, out, 3, 3), 0.0, 0.0);
            sparse_free(out);
        }

        /* A numeric failure on a different input must not contaminate the
         * next successful call with the same selected route. */
        out = (SparseMatrix *)(uintptr_t)1;
        ASSERT_ERR(sparse_svd_lowrank_sparse(nonfinite, 2, 0.0, &out), SPARSE_ERR_NUMERIC);
        ASSERT_NULL(out);
        out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out)
            sparse_free(out);

        /* A high finite threshold and the all-zero shortcut both produce
         * caller-owned, structurally valid empty matrices that can be freed
         * and recreated under either route. */
        out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, DBL_MAX, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 3, 3, 0));
            sparse_free(out);
        }
        out = NULL;
        ASSERT_ERR(sparse_svd_lowrank_sparse(zero, 2, 0.0, &out), SPARSE_OK);
        ASSERT_NOT_NULL(out);
        if (out) {
            ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 3, 3, 0));
            sparse_free(out);
        }

        s228_assert_input_unchanged(A, expected_input, 3, 3, 3);
    }

    sparse_free(baseline);

cleanup_environment:
    sparse_alloc_test_reset();
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
cleanup_matrices:
    sparse_free(A);
    sparse_free(zero);
    sparse_free(nonfinite);
}

static void test_s228_lowrank_frozen_error_precedence(void) {
    const double diagonal[] = {4.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(2, 2, diagonal, 2);
    SparseMatrix *factored = tf_svd_make_diag_matrix(2, 2, diagonal, 2);
    SparseMatrix *permuted = tf_svd_make_diag_matrix(2, 2, diagonal, 2);
    ASSERT_NOT_NULL(A);
    ASSERT_NOT_NULL(factored);
    ASSERT_NOT_NULL(permuted);
    if (!A || !factored || !permuted)
        goto cleanup;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved)
        goto cleanup;

    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "invalid-precedence"), 0);

    /* NULL result is checked without dereference; every later failure with a
     * valid result pointer publishes NULL before inspecting other inputs. */
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, NULL), SPARSE_ERR_NULL);
    SparseMatrix *out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(NULL, 1, 0.0, &out), SPARSE_ERR_NULL);
    ASSERT_NULL(out);

    /* Rank precedes matrix state, tolerance, and selector parsing. */
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 0, NAN, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    /* Matrix state precedes tolerance and selector parsing. */
    ASSERT_ERR(sparse_mark_factored(factored), SPARSE_OK);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(factored, 1, NAN, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    permuted->row_perm[0] = 1;
    permuted->row_perm[1] = 0;
    permuted->inv_row_perm[0] = 1;
    permuted->inv_row_perm[1] = 0;
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(permuted, 1, NAN, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    /* Tolerance precedes selector parsing; with valid earlier arguments the
     * malformed selector is then the reported failure. */
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, NAN, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);
    out = (SparseMatrix *)(uintptr_t)1;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_ERR_BADARG);
    ASSERT_NULL(out);

    /* Restoring a valid selector proves all rejected calls left the reusable
     * input and publication state clean. */
    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "on"), 0);
    out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_TRUE(s228_lowrank_output_structure_is_valid(out, 2, 2, 1));
        sparse_free(out);
    }

    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);

cleanup:
    sparse_alloc_test_reset();
    sparse_free(A);
    sparse_free(factored);
    sparse_free(permuted);
}

static void test_s228_lowrank_memory_accounting_categories(void) {
    const double diagonal[] = {6.0, 3.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(3, 3, diagonal, 3);
    SparseMatrix *zero = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    ASSERT_NOT_NULL(zero);
    if (!A || !zero)
        goto cleanup_matrices;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved)
        goto cleanup_matrices;

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    SparseMatrix *default_out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &default_out), SPARSE_OK);
    ASSERT_NOT_NULL(default_out);
    sparse_svd_lowrank_metrics_t default_metrics;
    sparse_svd_lowrank_metrics_get(&default_metrics);
    ASSERT_TRUE(default_metrics.valid);
    ASSERT_EQ(default_metrics.output_nnz, 2);
    ASSERT_EQ(default_metrics.reconstruction_scratch_peak_bytes, 0);
    ASSERT_EQ(default_metrics.reconstruction_scratch_allocations, 0);
    ASSERT_EQ(default_metrics.retained_factor_bytes, 21 * sizeof(double));
    ASSERT_EQ(default_metrics.retained_factor_allocations, 3);
    ASSERT_EQ(default_metrics.sparse_node_slab_bytes, sizeof(NodeSlab));
    ASSERT_EQ(default_metrics.sparse_node_slab_allocations, 1);

    ASSERT_EQ(tf_setenv("SPARSE_SVD_LOWRANK_OUTER", "off"), 0);
    SparseMatrix *dense_out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, &dense_out), SPARSE_OK);
    ASSERT_NOT_NULL(dense_out);
    sparse_svd_lowrank_metrics_t dense_metrics;
    sparse_svd_lowrank_metrics_get(&dense_metrics);
    ASSERT_TRUE(dense_metrics.valid);
    ASSERT_EQ(dense_metrics.reconstruction_scratch_peak_bytes, 9 * sizeof(double));
    ASSERT_EQ(dense_metrics.reconstruction_scratch_allocations, 1);
    ASSERT_EQ(dense_metrics.bidiag_work_peak_bytes, default_metrics.bidiag_work_peak_bytes);
    ASSERT_EQ(dense_metrics.retained_factor_bytes, default_metrics.retained_factor_bytes);
    ASSERT_EQ(dense_metrics.sparse_shell_map_bytes, default_metrics.sparse_shell_map_bytes);
    ASSERT_EQ(dense_metrics.sparse_node_slab_bytes, default_metrics.sparse_node_slab_bytes);
    if (default_out && dense_out)
        ASSERT_NEAR(tf_svd_sparse_sparse_rel_frobenius_diff(default_out, dense_out, 3, 3), 0.0,
                    0.0);

    SparseMatrix *zero_out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(zero, 2, 0.0, &zero_out), SPARSE_OK);
    ASSERT_NOT_NULL(zero_out);
    sparse_svd_lowrank_metrics_t zero_metrics;
    sparse_svd_lowrank_metrics_get(&zero_metrics);
    ASSERT_TRUE(zero_metrics.valid);
    ASSERT_EQ(zero_metrics.output_nnz, 0);
    ASSERT_EQ(zero_metrics.reconstruction_scratch_peak_bytes, 0);
    ASSERT_EQ(zero_metrics.reconstruction_scratch_allocations, 0);
    ASSERT_EQ(zero_metrics.sparse_node_slab_bytes, 0);
    ASSERT_EQ(zero_metrics.sparse_node_slab_allocations, 0);

    sparse_free(default_out);
    sparse_free(dense_out);
    sparse_free(zero_out);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);

cleanup_matrices:
    sparse_free(A);
    sparse_free(zero);
}

static void test_s228_lowrank_wide_extraction_memory_accounting(void) {
    double diagonal[32];
    for (size_t i = 0; i < sizeof(diagonal) / sizeof(diagonal[0]); i++)
        diagonal[i] = ldexp(1.0, 5 - (int)i);
    SparseMatrix *A = tf_svd_make_diag_matrix(256, 1024, diagonal, 32);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const char *previous = getenv("SPARSE_SVD_LOWRANK_OUTER");
    char *saved = NULL;
    if (previous) {
        size_t saved_len = strlen(previous) + 1;
        saved = malloc(saved_len);
        ASSERT_NOT_NULL(saved);
        if (saved)
            memcpy(saved, previous, saved_len);
    }
    if (previous && !saved) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"), 0);
    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 24, 1e-9, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    sparse_svd_lowrank_metrics_t metrics;
    sparse_svd_lowrank_metrics_get(&metrics);
    ASSERT_TRUE(metrics.valid);
    ASSERT_EQ(metrics.output_nnz, 24);
    ASSERT_EQ(metrics.bidiag_work_peak_bytes, 6305760);
    ASSERT_EQ(metrics.bidiag_work_allocations, 534);
    ASSERT_EQ(metrics.retained_factor_bytes, 2623488);
    ASSERT_EQ(metrics.reconstruction_scratch_peak_bytes, 0);
    ASSERT_EQ(metrics.reconstruction_scratch_allocations, 0);

    sparse_free(out);
    ASSERT_EQ(saved ? tf_setenv("SPARSE_SVD_LOWRANK_OUTER", saved)
                    : tf_unsetenv("SPARSE_SVD_LOWRANK_OUTER"),
              0);
    free(saved);
    sparse_free(A);
}

static void test_s228_lowrank_empty_wide_memory_accounting(void) {
    SparseMatrix *A = sparse_create(2, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    sparse_svd_lowrank_metrics_t metrics;
    sparse_svd_lowrank_metrics_get(&metrics);
    ASSERT_TRUE(metrics.valid);
    ASSERT_EQ(metrics.output_nnz, 0);
    ASSERT_EQ(metrics.bidiag_work_allocations, 22);
    ASSERT_EQ(metrics.sparse_node_slab_allocations, 0);

    sparse_free(out);
    sparse_free(A);
}

static void test_s228_lowrank_wide_underflowed_entry_memory_accounting(void) {
    SparseMatrix *A = sparse_create(2, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, DBL_TRUE_MIN), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(A), 1);
    ASSERT_ERR(sparse_scale(A, 0.25), SPARSE_OK);
    ASSERT_EQ(sparse_nnz(A), 1);
    ASSERT_NEAR(sparse_get(A, 0, 0), 0.0, 0.0);

    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 1, 0.0, &out), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    sparse_svd_lowrank_metrics_t metrics;
    sparse_svd_lowrank_metrics_get(&metrics);
    ASSERT_TRUE(metrics.valid);
    ASSERT_EQ(metrics.output_nnz, 0);
    /* The transpose still allocates its structural entry buffer and tails,
     * but its builder drops the underflowed zero and allocates no node slab. */
    ASSERT_EQ(metrics.bidiag_work_allocations, 25);

    sparse_free(out);
    sparse_free(A);
}

static void test_lowrank_sparse_diagonal(void) {
    const double diag[4] = {10.0, 5.0, 2.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(4, 4, diag, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    SparseMatrix *out = NULL;
    sparse_err_t err = sparse_svd_lowrank_sparse(A, 2, 0.0, &out);
    ASSERT_EQ(err, SPARSE_OK);
    ASSERT_NOT_NULL(out);

    /* Rank-2 of diag(10,5,2,1) = diag(10,5,0,0) */
    ASSERT_NEAR(sparse_get(out, 0, 0), 10.0, 1e-10);
    ASSERT_NEAR(sparse_get(out, 1, 1), 5.0, 1e-10);
    ASSERT_NEAR(sparse_get(out, 2, 2), 0.0, 1e-10);
    ASSERT_NEAR(sparse_get(out, 3, 3), 0.0, 1e-10);

    sparse_free(out);
    sparse_free(A);
}

/* Sparsity reduction with drop_tol */
static void test_lowrank_sparse_sparsity(void) {
    SparseMatrix *A = sparse_create(6, 6);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Tridiagonal */
    for (idx_t i = 0; i < 6; i++) {
        sparse_insert(A, i, i, 10.0 * (double)(i + 1));
        if (i + 1 < 6)
            sparse_insert(A, i, i + 1, 1.0);
        if (i > 0)
            sparse_insert(A, i, i - 1, 1.0);
    }
    idx_t orig_nnz = sparse_nnz(A);

    /* Rank-2 with drop_tol=0.5: should drop small entries */
    SparseMatrix *out = NULL;
    sparse_err_t err = sparse_svd_lowrank_sparse(A, 2, 0.5, &out);
    ASSERT_EQ(err, SPARSE_OK);
    ASSERT_NOT_NULL(out);

    idx_t out_nnz = sparse_nnz(out);
    printf("    sparse lowrank: orig_nnz=%d, out_nnz=%d\n", (int)orig_nnz, (int)out_nnz);
    ASSERT_TRUE(out_nnz <= orig_nnz);
    ASSERT_TRUE(out_nnz > 0);

    sparse_free(out);
    sparse_free(A);
}

/* Compare with dense lowrank: ||sparse - dense||_F < drop_tol * sqrt(m*n) */
static void test_lowrank_sparse_vs_dense(void) {
    SparseMatrix *A = sparse_create(5, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* Tridiagonal */
    for (idx_t i = 0; i < 5; i++) {
        sparse_insert(A, i, i, 3.0 * (double)(i + 1));
        if (i + 1 < 5)
            sparse_insert(A, i, i + 1, 1.0);
        if (i > 0)
            sparse_insert(A, i, i - 1, 1.0);
    }

    idx_t rank_k = 3;
    double drop_tol = 0.01;

    /* Dense low-rank */
    double *dense = NULL;
    sparse_err_t err = sparse_svd_lowrank(A, rank_k, &dense);
    ASSERT_EQ(err, SPARSE_OK);

    /* Sparse low-rank */
    SparseMatrix *sp = NULL;
    err = sparse_svd_lowrank_sparse(A, rank_k, drop_tol, &sp);
    ASSERT_EQ(err, SPARSE_OK);

    /* Dense low-rank is 5×5 column-major. */
    double frob = tf_svd_sparse_dense_frobenius_diff(sp, dense, 5, 5, 5);
    printf("    sparse vs dense lowrank diff: %.2e (tol*sqrt(mn)=%.2e)\n", frob,
           drop_tol * sqrt(25.0));
    ASSERT_TRUE(frob < drop_tol * sqrt(25.0));

    free(dense);
    sparse_free(sp);
    sparse_free(A);
}

/* k=1 on rank-1 matrix: result ≈ original */
static void test_lowrank_sparse_rank1(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: all entries = row+1 */
    for (idx_t i = 0; i < 3; i++)
        for (idx_t j = 0; j < 3; j++)
            sparse_insert(A, i, j, (double)(i + 1));

    SparseMatrix *out = NULL;
    sparse_err_t err = sparse_svd_lowrank_sparse(A, 1, 0.0, &out);
    ASSERT_EQ(err, SPARSE_OK);
    ASSERT_NOT_NULL(out);

    double max_err = tf_svd_sparse_dense_max_abs_diff(
        out, (const double[]){1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0}, 3, 3, 3);
    printf("    rank-1 sparse lowrank max error: %.2e\n", max_err);
    ASSERT_TRUE(max_err < 1e-8);

    sparse_free(out);
    sparse_free(A);
}

/* Rectangular matrix: correct dimensions */
static void test_lowrank_sparse_rectangular(void) {
    SparseMatrix *A = sparse_create(4, 6);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < 4; i++)
        sparse_insert(A, i, i, (double)(5 - i));

    SparseMatrix *out = NULL;
    sparse_err_t err = sparse_svd_lowrank_sparse(A, 2, 0.0, &out);
    ASSERT_EQ(err, SPARSE_OK);
    ASSERT_NOT_NULL(out);

    ASSERT_EQ(sparse_rows(out), 4);
    ASSERT_EQ(sparse_cols(out), 6);
    ASSERT_NEAR(sparse_get(out, 0, 0), 5.0, 1e-10);
    ASSERT_NEAR(sparse_get(out, 1, 1), 4.0, 1e-10);
    ASSERT_NEAR(sparse_get(out, 2, 2), 0.0, 1e-10);

    sparse_free(out);
    sparse_free(A);
}

static void test_lowrank_rectangular_dense_sparse_consistency(void) {
    const double diag[5] = {8.0, 4.0, 2.0, 1.0, 0.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(5, 7, diag, 5);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const idx_t rank_k = 3;
    double *dense = NULL;
    sparse_err_t err = sparse_svd_lowrank(A, rank_k, &dense);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }
    ASSERT_NOT_NULL(dense);
    if (!dense) {
        sparse_free(A);
        return;
    }

    SparseMatrix *sp = NULL;
    err = sparse_svd_lowrank_sparse(A, rank_k, 0.0, &sp);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        free(dense);
        sparse_free(A);
        return;
    }
    ASSERT_NOT_NULL(sp);
    if (!sp) {
        free(dense);
        sparse_free(A);
        return;
    }

    double dense_err = tf_svd_dense_lowrank_frobenius_error(A, dense, 5, 7, 5);
    double sparse_dense_diff = tf_svd_sparse_dense_frobenius_diff(sp, dense, 5, 7, 5);

    ASSERT_EQ(sparse_rows(sp), 5);
    ASSERT_EQ(sparse_cols(sp), 7);
    ASSERT_NEAR(dense_err, 1.0, 1e-10);
    ASSERT_NEAR(sparse_dense_diff, 0.0, 1e-10);
    ASSERT_NEAR(sparse_get(sp, 0, 0), 8.0, 1e-10);
    ASSERT_NEAR(sparse_get(sp, 1, 1), 4.0, 1e-10);
    ASSERT_NEAR(sparse_get(sp, 2, 2), 2.0, 1e-10);
    ASSERT_NEAR(sparse_get(sp, 3, 3), 0.0, 1e-10);
    printf("    rectangular lowrank dense/sparse: dense_err=%.6f, sparse_dense_diff=%.3e\n",
           dense_err, sparse_dense_diff);

    free(dense);
    sparse_free(sp);
    sparse_free(A);
}

/* The retained dense compatibility route and maintained outer route must
 * reconstruct the same matrix within the frozen numerical tolerance. */
static void test_sparse_svd_lowrank_outer_product_matches_dense(void) {
    /* Small synthetic SPD with known rank-4 structure: 32×32 diagonal
     * with σ = {10, 5, 1, 0.1, 0, 0, ...} → rank-k=4 reconstruction
     * recovers the first four entries exactly. */
    const idx_t n = 32;
    SparseMatrix *A = sparse_create(n, n);
    REQUIRE_OK(A ? SPARSE_OK : SPARSE_ERR_ALLOC);
    sparse_insert(A, 0, 0, 10.0);
    sparse_insert(A, 1, 1, 5.0);
    sparse_insert(A, 2, 2, 1.0);
    sparse_insert(A, 3, 3, 0.1);
    /* Remaining diagonals are zero (recovers rank-4 within the
     * threshold even at the default eps · σ_max cutoff). */

    const idx_t rank_k = 4;
    const double drop_tol = 1e-8;

    SparseMatrix *A_off = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, "off");
    SparseMatrix *A_on = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, "on");
    if (!A_off || !A_on) {
        sparse_free(A_off);
        sparse_free(A_on);
        sparse_free(A);
        return;
    }

    double rel_residual = tf_svd_sparse_sparse_rel_frobenius_diff(A_off, A_on, n, n);

    fprintf(stderr, "    outer-product vs dense: ||A_off - A_on||_F / ||A_off||_F = %.3e\n",
            rel_residual);

    ASSERT_TRUE(rel_residual < 1e-10);

    sparse_free(A_off);
    sparse_free(A_on);
    sparse_free(A);
}

/* Sprint 29 Day 2 — Item 1: outer-product accumulator corpus-safety.
 *
 * Loads nos4 + bcsstk04 from SuiteSparse + runs both env-off (existing
 * dense-intermediate path) + env-on (outer-product) at rank_k ∈
 * {10, 50}; asserts relative-Frobenius residual ≤ 1e-10 on every
 * fixture × rank_k cell.  Extends the 32×32 synthetic `matches_dense`
 * test with real-world SPD structure (sparsity + conditioning) so
 * the per-cell summation-order equivalence holds across realistic
 * SVD spectra.
 *
 * bcsstk14 (n=1806) is excluded: `sparse_svd_lowrank_sparse` runs a
 * full economy SVD which on n=1806 takes > 5 min — too slow for the
 * CI unit-test gate.  Day-2 corpus bench (`/tmp/bench_lowrank_day2.c`)
 * covers bcsstk14 separately + captures wall + memory metrics to
 * `lowrank_sweep_day2.txt`. */
static void test_sparse_svd_lowrank_outer_product_corpus_safety(void) {
    const char *paths[] = {
        SS_DIR "/nos4.mtx",
        SS_DIR "/bcsstk04.mtx",
    };
    const char *names[] = {"nos4", "bcsstk04"};
    const idx_t rank_ks[] = {10, 50};
    const size_t n_fixtures = sizeof(paths) / sizeof(paths[0]);
    const size_t n_ranks = sizeof(rank_ks) / sizeof(rank_ks[0]);

    for (size_t fi = 0; fi < n_fixtures; fi++) {
        SparseMatrix *A = NULL;
        sparse_err_t rc = sparse_load_mm(&A, paths[fi]);
        if (rc != SPARSE_OK) {
            printf("    skipped %s (load rc=%d)\n", names[fi], (int)rc);
            continue;
        }
        idx_t m = sparse_rows(A);
        idx_t n_cols = sparse_cols(A);
        idx_t kmax = (m < n_cols) ? m : n_cols;

        for (size_t ki = 0; ki < n_ranks; ki++) {
            idx_t rank_k = rank_ks[ki];
            if (rank_k > kmax)
                continue;
            const double drop_tol = 1e-8;

            SparseMatrix *A_off = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, "off");
            SparseMatrix *A_on = s228_run_explicit_lowrank_route(A, rank_k, drop_tol, "on");
            if (!A_off || !A_on) {
                sparse_free(A_off);
                sparse_free(A_on);
                continue;
            }

            /* Frobenius residual across the entire m×n_cols matrix.
             * `sparse_get` returns 0.0 for missing entries which is the
             * correct semantic for the residual computation. */
            double rel_residual = tf_svd_sparse_sparse_rel_frobenius_diff(A_off, A_on, m, n_cols);
            fprintf(stderr, "    %s k=%d: rel_residual = %.3e\n", names[fi], (int)rank_k,
                    rel_residual);
            ASSERT_TRUE(rel_residual < 1e-10);

            sparse_free(A_off);
            sparse_free(A_on);
        }

        sparse_free(A);
    }
}

/* Sprint 29 Day 3 — Item 2: full-mode SVD U/V output.
 *
 * Day 3 lights up `economy=0` (the previously-rejected full SVD path).
 * Full mode pads U from m×k to m×m and V^T from k×n to n×n via MGS
 * over canonical unit vectors (see full_uv_design_day3.md).  This test
 * pins the orthonormality contract: U^T·U = I_m and V·V^T = I_n on a
 * dense 16×8 fixture (k = 8, so U gets 8 padded columns and V^T is
 * already 8×8 = square).
 *
 * Fixture: 16×8 dense matrix with deterministic distinct entries (no
 * RNG — the test is reproducible across platforms). */
static void test_svd_full_u_v_orthonormality(void) {
    const idx_t m = 16, n_cols = 8;
    SparseMatrix *A = tf_svd_make_full_uv_fixture_16x8();
    REQUIRE_OK(A ? SPARSE_OK : SPARSE_ERR_ALLOC);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 0};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_EQ(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    ASSERT_EQ(svd.m, m);
    ASSERT_EQ(svd.n, n_cols);
    ASSERT_EQ(svd.k, n_cols); /* k = min(m, n) = 8 */
    ASSERT_TRUE(svd.U != NULL);
    ASSERT_TRUE(svd.Vt != NULL);

    /* U is m×m column-major.  Check ||U^T·U - I_m||_F. */
    double u_orth_err = 0.0;
    for (idx_t i = 0; i < m; i++) {
        for (idx_t j = 0; j < m; j++) {
            double dot = 0.0;
            for (idx_t r = 0; r < m; r++)
                dot += svd.U[(size_t)i * (size_t)m + (size_t)r] *
                       svd.U[(size_t)j * (size_t)m + (size_t)r];
            double target = (i == j) ? 1.0 : 0.0;
            double d = dot - target;
            u_orth_err += d * d;
        }
    }
    u_orth_err = sqrt(u_orth_err);
    fprintf(stderr, "    full U (16x16) ||U^T U - I||_F = %.3e\n", u_orth_err);
    ASSERT_TRUE(u_orth_err < 1e-10);

    /* Vt is n×n column-major with full-mode leading dimension n_cols.
     * Check ||Vt·Vt^T - I_n||_F (rows of Vt are orthonormal). */
    double v_orth_err = tf_svd_vt_row_orthogonality_error(svd.Vt, n_cols, n_cols, n_cols);
    fprintf(stderr, "    full Vt (8x8)  ||Vt Vt^T - I||_F = %.3e\n", v_orth_err);
    ASSERT_TRUE(v_orth_err < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Sprint 29 Day 4 — Item 2 close: economy-mode bit-identical to Sprint 28.
 *
 * After Sprint 29 Day 3 lit up the `economy=0` full-mode path, the
 * existing `economy=1` (thin SVD) path must produce identical sigma /
 * U cols / V^T rows for the singular triplets it shares with full
 * mode.  This test pins that contract: run both modes on the same
 * 16×8 fixture, assert:
 *   - sigma[0..k-1] bit-equal (same values, same order)
 *   - U columns 0..k-1 bit-equal (same m·k entries in same offsets)
 *   - V^T rows 0..k-1 bit-equal at their respective leading dims
 *     (economy leading dim = k; full leading dim = n)
 *
 * Day-3's sort restructure moved the column-permutation step ahead of
 * the V → V^T transpose; this test guards against the restructure
 * accidentally producing a different singular-triplet ordering than
 * the Sprint 28 post-transpose path.  Singular values are identical
 * because the QR iteration is deterministic, and a stable sort on the
 * same input produces the same permutation either way. */
static void test_svd_full_u_v_economy_mode_unchanged(void) {
    const idx_t m = 16, n_cols = 8;
    SparseMatrix *A = tf_svd_make_full_uv_fixture_16x8();
    REQUIRE_OK(A ? SPARSE_OK : SPARSE_ERR_ALLOC);

    sparse_svd_opts_t econ_opts = {.compute_uv = 1, .economy = 1};
    sparse_svd_t econ;
    sparse_err_t err = sparse_svd_compute(A, &econ_opts, &econ);
    ASSERT_EQ(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    sparse_svd_opts_t full_opts = {.compute_uv = 1, .economy = 0};
    sparse_svd_t full;
    err = sparse_svd_compute(A, &full_opts, &full);
    ASSERT_EQ(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_svd_free(&econ);
        sparse_free(A);
        return;
    }

    ASSERT_EQ(econ.k, n_cols);
    ASSERT_EQ(full.k, n_cols);
    ASSERT_EQ(econ.economy, 1);
    ASSERT_EQ(full.economy, 0);

    /* sigma[0..k-1] bit-equal. */
    for (idx_t i = 0; i < econ.k; i++) {
        ASSERT_TRUE(econ.sigma[i] == full.sigma[i]);
    }

    /* U columns 0..k-1 bit-equal — both have leading dim m, so the first
     * m·k entries are at the same offsets in both buffers. */
    for (idx_t s = 0; s < econ.k; s++) {
        for (idx_t r = 0; r < m; r++) {
            double e_val = econ.U[(size_t)s * (size_t)m + (size_t)r];
            double f_val = full.U[(size_t)s * (size_t)m + (size_t)r];
            ASSERT_TRUE(e_val == f_val);
        }
    }

    /* V^T rows 0..k-1 bit-equal at their respective leading dims.
     * Economy Vt[i, j] = econ.Vt[j*k + i]; full Vt[i, j] = full.Vt[j*n + i]. */
    for (idx_t i = 0; i < econ.k; i++) {
        for (idx_t j = 0; j < n_cols; j++) {
            double e_val = econ.Vt[(size_t)j * (size_t)econ.k + (size_t)i];
            double f_val = full.Vt[(size_t)j * (size_t)n_cols + (size_t)i];
            ASSERT_TRUE(e_val == f_val);
        }
    }

    fprintf(stderr,
            "    economy/full bit-identical on 16x8 fixture: sigma + U[:, 0..%d] + "
            "Vt[0..%d, :]\n",
            (int)econ.k - 1, (int)econ.k - 1);

    sparse_svd_free(&econ);
    sparse_svd_free(&full);
    sparse_free(A);
}

/* Sprint 29 Day 3 — Item 2: full-mode reconstruction.
 *
 * Pins the reconstruction identity for full-mode output: only the
 * first k columns of U_full and the first k rows of Vt_full enter the
 * sum (since sigma has only k entries) so the reconstruction residual
 * matches economy mode within roundoff.  This test guards against
 * regressions in the leading-dim handling — Vt's stride changes from
 * k (economy) to n (full), and a stride bug would surface as a large
 * reconstruction residual.
 *
 * Same 16×8 fixture as `test_svd_full_u_v_orthonormality`. */
static void test_svd_full_u_v_reconstruction(void) {
    const idx_t m = 16, n_cols = 8;
    SparseMatrix *A = tf_svd_make_full_uv_fixture_16x8();
    REQUIRE_OK(A ? SPARSE_OK : SPARSE_ERR_ALLOC);

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 0};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_EQ(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    /* Full-mode storage: U leading dim m, Vt leading dim n_cols. */
    double rel_resid = tf_svd_reconstruction_rel_frobenius(A, &svd, m, n_cols);
    fprintf(stderr, "    full-mode recon: ||A - U Sigma Vt||_F / ||A||_F = %.3e\n", rel_resid);
    ASSERT_TRUE(rel_resid < 1e-10);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* Sprint 103 Day 11: claim-owned SVD diagonal/rank/full-UV evidence.
 *
 * Fixture key: svd_diag6_rank_threshold_claim.
 * Taxonomy: spd-diag-separated / rank-sensitive.
 *
 * The diagonal spectrum is exact, so this test separates singular-value
 * agreement, reconstruction residual, U/Vt orthogonality, and rank-threshold
 * behavior instead of treating a successful SVD call as one broad proof. */
static void test_s103_svd_diag6_rank_threshold_claim(void) {
    const idx_t n = 6;
    const double diag[6] = {9.0, 5.0, 2.0, 1e-9, 0.0, 0.0};
    SparseMatrix *A = sparse_create(n, n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < n; i++) {
        if (diag[i] != 0.0)
            sparse_insert(A, i, i, diag[i]);
    }

    sparse_svd_opts_t opts = {.compute_uv = 1, .economy = 0};
    sparse_svd_t svd;
    sparse_err_t err = sparse_svd_compute(A, &opts, &svd);
    ASSERT_EQ(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_free(A);
        return;
    }
    ASSERT_EQ(svd.m, n);
    ASSERT_EQ(svd.n, n);
    ASSERT_EQ(svd.k, n);
    ASSERT_TRUE(svd.U != NULL);
    ASSERT_TRUE(svd.Vt != NULL);
    if (!svd.U || !svd.Vt) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }

    ASSERT_NEAR(svd.sigma[0], 9.0, 1e-10);
    ASSERT_NEAR(svd.sigma[1], 5.0, 1e-10);
    ASSERT_NEAR(svd.sigma[2], 2.0, 1e-10);
    ASSERT_NEAR(svd.sigma[3], 1e-9, 1e-12);
    ASSERT_TRUE(svd.sigma[4] < 1e-12);
    ASSERT_TRUE(svd.sigma[5] < 1e-12);

    double u_orth = tf_dense_column_orthogonality_error(svd.U, n, n);
    ASSERT_TRUE(u_orth < 1e-10);

    double vt_orth = tf_svd_vt_row_orthogonality_error(svd.Vt, n, n, n);
    ASSERT_TRUE(vt_orth < 1e-10);

    double rel_resid = tf_svd_reconstruction_rel_frobenius(A, &svd, n, n);
    ASSERT_TRUE(rel_resid < 1e-10);

    idx_t rank = -1;
    err = sparse_svd_rank(A, 1e-10, &rank);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }
    idx_t rank_1e10 = rank;
    ASSERT_EQ(rank_1e10, 4);
    err = sparse_svd_rank(A, 1e-8, &rank);
    ASSERT_ERR(err, SPARSE_OK);
    if (err != SPARSE_OK) {
        sparse_svd_free(&svd);
        sparse_free(A);
        return;
    }
    idx_t rank_1e8 = rank;
    ASSERT_EQ(rank_1e8, 3);

    fprintf(stderr,
            "    s103 SVD diag6: rel_recon=%.3e, U_orth=%.3e, Vt_orth=%.3e, "
            "rank(1e-10)=%" SPARSE_PRIDX ", rank(1e-8)=%" SPARSE_PRIDX "\n",
            rel_resid, u_orth, vt_orth, rank_1e10, rank_1e8);

    sparse_svd_free(&svd);
    sparse_free(A);
}

/* NULL and bad args */
static void test_lowrank_sparse_errors(void) {
    SparseMatrix *out = NULL;
    ASSERT_ERR(sparse_svd_lowrank_sparse(NULL, 2, 0.0, &out), SPARSE_ERR_NULL);
    ASSERT_TRUE(out == NULL);

    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1.0);

    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 0, 0.0, &out), SPARSE_ERR_BADARG);
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 4, 0.0, &out), SPARSE_ERR_BADARG);
    ASSERT_ERR(sparse_svd_lowrank_sparse(A, 2, 0.0, NULL), SPARSE_ERR_NULL);

    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Condition number tests
 * ═══════════════════════════════════════════════════════════════════════ */

/* Identity matrix: cond = 1.0 */
static void test_cond_identity(void) {
    SparseMatrix *A = sparse_create(4, 4);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    for (idx_t i = 0; i < 4; i++)
        sparse_insert(A, i, i, 1.0);

    assert_svd_cond_near(A, 1.0, 1e-10, "identity4");

    sparse_free(A);
}

/* Diagonal with known condition number */
static void test_cond_diagonal(void) {
    const double diag[3] = {100.0, 10.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(3, 3, diag, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    assert_svd_cond_near(A, 100.0, 1e-8, "diag(100,10,1)");

    sparse_free(A);
}

/* Singular matrix: cond = INFINITY */
static void test_cond_singular(void) {
    SparseMatrix *A = sparse_create(3, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* rank-1: all rows identical */
    for (idx_t i = 0; i < 3; i++)
        for (idx_t j = 0; j < 3; j++)
            sparse_insert(A, i, j, 1.0);

    assert_svd_cond_inf(A, "rank-1 3x3");

    sparse_free(A);
}

/* 1×1 nonzero: cond = 1.0 */
static void test_cond_1x1(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 42.0);

    assert_svd_cond_near(A, 1.0, 1e-10, "1x1 nonzero");

    sparse_free(A);
}

/* 1×1 zero: cond = INFINITY */
static void test_cond_1x1_zero(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* No entries → zero matrix */

    assert_svd_cond_inf(A, "1x1 zero");

    sparse_free(A);
}

/* Rectangular matrix: cond based on min(m,n) singular values */
static void test_cond_rectangular(void) {
    const double diag[2] = {3.0, 1.0};
    SparseMatrix *A = tf_svd_make_diag_matrix(4, 2, diag, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    /* A = [3 0; 0 1; 0 0; 0 0] → sigma = [3, 1], cond = 3 */

    assert_svd_cond_near(A, 3.0, 1e-8, "4x2 diag(3,1)");

    sparse_free(A);
}

/* Ill-conditioned matrix: large condition number */
static void test_cond_ill_conditioned(void) {
    const double diag[3] = {1e6, 1.0, 1e-6};
    SparseMatrix *A = tf_svd_make_diag_matrix(3, 3, diag, 3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    assert_svd_cond_near(A, 1e12, 1e6, "diag(1e6,1,1e-6)"); /* 1e6 / 1e-6 = 1e12 */

    sparse_free(A);
}

/* NULL input */
static void test_cond_null(void) {
    sparse_err_t err;
    double c = sparse_cond(NULL, &err);
    ASSERT_EQ(err, SPARSE_ERR_NULL);
    ASSERT_TRUE(isinf(c) && c > 0.0);

    /* NULL err pointer should not crash */
    c = sparse_cond(NULL, NULL);
    ASSERT_TRUE(isinf(c) && c > 0.0);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Test suite
 * ═══════════════════════════════════════════════════════════════════════ */

int main(void) {
    TEST_SUITE_BEGIN("SVD");

    /* Golub-Kahan extraction (Day 4) */
    RUN_TEST(test_gk_extract_3x3);
    RUN_TEST(test_gk_extract_tall);
    RUN_TEST(test_gk_extract_wide);
    RUN_TEST(test_svd_basic_sigma);
    RUN_TEST(test_svd_external_dense_reference_rect_fullrank_6x4);
    RUN_TEST(test_svd_external_dense_reference_rankdef_duplicate_5x4);
    RUN_TEST(test_svd_external_dense_reference_wide_fullrank_4x6);

    /* Golub-Kahan validation (Day 5) */
    RUN_TEST(test_gk_square_5x5);
    RUN_TEST(test_gk_tall_ortho);
    RUN_TEST(test_gk_wide_ortho);
    RUN_TEST(test_gk_rank_deficient);
    RUN_TEST(test_gk_nos4);
    RUN_TEST(test_gk_west0067);
    RUN_TEST(test_gk_1x1);
    RUN_TEST(test_svd_with_uv);

    /* Bidiagonal SVD iteration (Day 6) */
    RUN_TEST(test_bidiag_svd_diagonal);
    RUN_TEST(test_bidiag_svd_2x2);
    RUN_TEST(test_bidiag_svd_3x3_uv);
    RUN_TEST(test_bidiag_svd_k1);

    /* SVD convergence (Day 7) */
    RUN_TEST(test_svd_diagonal_5x5);
    RUN_TEST(test_svd_descending);
    RUN_TEST(test_svd_trace_invariant);
    RUN_TEST(test_svd_rank1);
    RUN_TEST(test_svd_rank1_uv);
    RUN_TEST(test_svd_rank2);
    RUN_TEST(test_svd_rank5_in_10x10);
    RUN_TEST(test_svd_rank1_square);
    RUN_TEST(test_svd_rank1_wide);
    RUN_TEST(test_svd_near_singular);
    RUN_TEST(test_svd_multi_zero_diag);
    RUN_TEST(test_svd_rank2_dense);
    RUN_TEST(test_svd_suitesparse_rank_deficient);

    /* SVD edge cases (Day 8) */
    RUN_TEST(test_bidiag_svd_zero_super);
    RUN_TEST(test_svd_all_zero);
    RUN_TEST(test_svd_repeated);
    RUN_TEST(test_svd_1x1);
    RUN_TEST(test_svd_null);
    RUN_TEST(test_svd_diag_20x20);

    /* Full SVD driver (Day 10) */
    RUN_TEST(test_svd_tall_10x5);
    RUN_TEST(test_svd_wide_5x10);
    RUN_TEST(test_svd_wide_5x10_uv);
    RUN_TEST(test_svd_sigma_only_vs_uv);
    RUN_TEST(test_svd_nos4);
    RUN_TEST(test_svd_west0067);
    RUN_TEST(test_svd_rank_vs_qr);
    RUN_TEST(test_svd_null_input);
    RUN_TEST(test_svd_rejects_factored_matrix_reuse);

    /* Partial SVD / Lanczos (Day 11) */
    RUN_TEST(test_partial_svd_null);
    RUN_TEST(test_partial_svd_bad_k);
    RUN_TEST(test_partial_svd_diag_10x10);
    RUN_TEST(test_partial_svd_external_dense_reference_diag6_k2);
    RUN_TEST(test_partial_svd_external_dense_reference_tall_diag_8x5_k3);
    RUN_TEST(test_partial_svd_external_dense_reference_vector_residual_diag6_k2);
    RUN_TEST(test_partial_svd_external_dense_reference_vector_residual_tall8x5_k3);
    RUN_TEST(test_partial_svd_external_dense_reference_vector_residual_nonsym_rect10x8_k3);
    RUN_TEST(test_partial_svd_rankdef_diag6x4_k2_range_projector);
    RUN_TEST(test_partial_svd_full_k);
    RUN_TEST(test_partial_svd_dense_8x8);
    RUN_TEST(test_partial_svd_tall);
    RUN_TEST(test_partial_svd_wide);
    RUN_TEST(test_partial_svd_nos4);

    /* Partial SVD validation (Day 12) */
    RUN_TEST(test_partial_svd_k1);
    RUN_TEST(test_partial_svd_rank_deficient);
    RUN_TEST(test_partial_svd_west0067);
    RUN_TEST(test_partial_svd_descending);
    RUN_TEST(test_partial_svd_timing);
    RUN_TEST(test_partial_svd_nonsymmetric);

    /* SVD applications (Day 13) */
    RUN_TEST(test_svd_rank_full);
    RUN_TEST(test_svd_rank_deficient);
    RUN_TEST(test_svd_rank_nearly_singular);
    RUN_TEST(test_svd_rank_diagonal_threshold_fixture);
    RUN_TEST(test_svd_qr_rank_dependent_row_fixture);
    RUN_TEST(test_svd_rank_null);
    RUN_TEST(test_pinv_diagonal);
    RUN_TEST(test_pinv_moore_penrose);
    RUN_TEST(test_pinv_null);
    RUN_TEST(test_pinv_rectangular);
    RUN_TEST(test_pinv_underdetermined_minnorm_solution);
    RUN_TEST(test_lowrank_diagonal);
    RUN_TEST(test_lowrank_error_bound);
    RUN_TEST(test_lowrank_errors);

    /* Partial SVD with vectors (Sprint 9 Day 4) */
    RUN_TEST(test_partial_svd_vectors_ortho);
    RUN_TEST(test_partial_svd_vectors_Av);
    RUN_TEST(test_partial_svd_vectors_vs_full);

    /* Partial SVD vector validation (Sprint 9 Day 5) */
    RUN_TEST(test_partial_svd_vectors_nos4);
    RUN_TEST(test_partial_svd_vectors_west0067);
    RUN_TEST(test_partial_svd_vectors_recon);
    RUN_TEST(test_partial_svd_vectors_rectangular_lowrank_recon);
    RUN_TEST(test_partial_svd_lowrank_diag6x4_k2_frobenius_optimality);
    RUN_TEST(test_partial_svd_max_iter_fail_closed_diag6_k2);
    RUN_TEST(test_partial_svd_vectors_k1);
    RUN_TEST(test_partial_svd_vectors_wide);
    RUN_TEST(test_partial_svd_no_vectors);

    /* Sparse low-rank output (Sprint 9 Day 6) */
    RUN_TEST(test_lowrank_sparse_diagonal);
    RUN_TEST(test_lowrank_sparse_sparsity);
    RUN_TEST(test_lowrank_sparse_vs_dense);
    RUN_TEST(test_lowrank_sparse_rank1);
    RUN_TEST(test_lowrank_sparse_rectangular);
    RUN_TEST(test_lowrank_rectangular_dense_sparse_consistency);
    RUN_TEST(test_lowrank_sparse_errors);
    /* Sprint 228 Day 3: each explicit reconstruction route is checked
     * independently against analytical square/tall/wide diagonal oracles,
     * including complete row/column structural invariants. */
    RUN_TEST(test_s228_lowrank_differential_square_core);
    RUN_TEST(test_s228_lowrank_differential_tall_core);
    RUN_TEST(test_s228_lowrank_differential_wide_core);
    /* Sprint 228 Day 4: frozen degenerate, clustered, rank-deficient,
     * threshold-boundary, cancellation, and finite-scale fixtures. */
    RUN_TEST(test_s228_lowrank_degenerate_zero_and_empty_pattern);
    RUN_TEST(test_s228_lowrank_clustered_and_rank_deficient);
    RUN_TEST(test_s228_lowrank_drop_threshold_ulp_boundary);
    RUN_TEST(test_s228_lowrank_signed_cancellation_and_large_scale);
    RUN_TEST(test_s228_lowrank_tiny_finite_scale);
    /* Sprint 228 Day 5: bounded seeded replay against an independently
     * accumulated long-double reference from accepted SVD factors. */
    RUN_TEST(test_s228_lowrank_seeded_differential_replay);
    /* Sprint 228 Day 6: checked factor extents plus explicit non-finite,
     * product-overflow, sum-overflow, partial-output cleanup, and retry
     * coverage for the lower-memory reconstruction route. */
    RUN_TEST(test_s228_outer_checked_dimensions_and_arguments);
    RUN_TEST(test_s228_outer_numeric_failure_destroys_partial_output);
    RUN_TEST(test_s228_outer_numeric_product_and_sum_overflow);
    /* Sprint 228 Day 7: bounded route is the default, exact `off` retains
     * compatibility, invalid values fail closed, and test overrides restore
     * the caller's environment exactly. */
    RUN_TEST(test_s228_lowrank_default_route_and_dense_compatibility);
    RUN_TEST(test_s228_lowrank_selector_validation_and_precedence);
    RUN_TEST(test_s228_lowrank_selector_environment_isolation);
    /* Sprint 228 Day 8: alternating route replay and the complete injectable
     * output-construction boundary through its first success index. */
    RUN_TEST(test_s228_lowrank_repeated_selector_sequence);
    RUN_TEST(test_s228_outer_reconstruction_allocation_failure_boundary);
    RUN_TEST(test_s228_public_lowrank_exhaustive_allocation_sweeps);
    RUN_TEST(test_s228_public_lowrank_numeric_and_argument_failure_corpus);
    RUN_TEST(test_s228_public_lowrank_nonfinite_computed_factors_fail_both_routes);
    RUN_TEST(test_s228_lowrank_mixed_route_failure_lifecycle);
    RUN_TEST(test_s228_lowrank_frozen_error_precedence);
    RUN_TEST(test_s228_lowrank_memory_accounting_categories);
    RUN_TEST(test_s228_lowrank_wide_extraction_memory_accounting);
    RUN_TEST(test_s228_lowrank_empty_wide_memory_accounting);
    RUN_TEST(test_s228_lowrank_wide_underflowed_entry_memory_accounting);
    /* Sprint 29 Day 2: outer-product accumulator (Item 1) lit up.
     * Day 1 landed the env-var scaffolding + failing-as-expected
     * test stub; Day 2 replaced the empty-matrix stub in
     * `src/sparse_svd.c::sparse_svd_lowrank_outer_product` with
     * the per-cell accumulator.  RUN_TESTs below pin the
     * differs-from-dense-by-≤-1e-10 contract on a 32×32 synthetic
     * (matches_dense) + corpus safety across nos4/bcsstk04/bcsstk14
     * at rank_k ∈ {10, 50} (corpus_safety). */
    RUN_TEST(test_sparse_svd_lowrank_outer_product_matches_dense);
    RUN_TEST(test_sparse_svd_lowrank_outer_product_corpus_safety);

    /* Sprint 29 Day 3: full-mode SVD (Item 2) — economy=0 lit up. */
    RUN_TEST(test_svd_full_u_v_orthonormality);
    RUN_TEST(test_svd_full_u_v_reconstruction);
    RUN_TEST(test_s103_svd_diag6_rank_threshold_claim);
    /* Sprint 29 Day 4 Item 2 close — economy mode bit-identical to Sprint 28. */
    RUN_TEST(test_svd_full_u_v_economy_mode_unchanged);

    /* Condition number (Sprint 9 Day 3) */
    RUN_TEST(test_cond_identity);
    RUN_TEST(test_cond_diagonal);
    RUN_TEST(test_cond_singular);
    RUN_TEST(test_cond_1x1);
    RUN_TEST(test_cond_1x1_zero);
    RUN_TEST(test_cond_rectangular);
    RUN_TEST(test_cond_ill_conditioned);
    RUN_TEST(test_cond_null);

    TEST_SUITE_END();
}
