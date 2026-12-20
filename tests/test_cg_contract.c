/* Expose the POSIX fileno declaration before any system header is included. */
#if !defined(_WIN32) && (!defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 200809L)
// NOLINTNEXTLINE(bugprone-reserved-identifier)
#define _POSIX_C_SOURCE 200809L
#endif

#include "sparse_cholesky.h"
#include "sparse_ilu.h"
#include "sparse_iterative.h"
#include "sparse_lu.h"
#include "sparse_matrix.h"
#include "sparse_types.h"
#include "test_framework.h"
#include "test_solver_helpers.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* POSIX-only headers used by the verbose-mode tests to suppress stderr
 * via dup/dup2 (portable across libcs that may not expose `stderr` as
 * a modifiable lvalue).  Skipped on Windows — verbose output is just
 * accepted as test-log noise there. */
#ifndef _WIN32
#include <fcntl.h>  /* O_WRONLY */
#include <unistd.h> /* dup, dup2, close, fileno */
#endif

#ifndef DATA_DIR
#define DATA_DIR "tests/data"
#endif
#define SS_DIR DATA_DIR "/suitesparse"

#include "test_iterative_shared_helpers.h"

static SparseMatrix *build_laplacian_2d(idx_t m) {
    idx_t n = m * m;
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < m; i++) {
        for (idx_t j = 0; j < m; j++) {
            idx_t row = i * m + j;
            sparse_insert(A, row, row, 4.0);
            if (j > 0)
                sparse_insert(A, row, row - 1, -1.0);
            if (j < m - 1)
                sparse_insert(A, row, row + 1, -1.0);
            if (i > 0)
                sparse_insert(A, row, row - m, -1.0);
            if (i < m - 1)
                sparse_insert(A, row, row + m, -1.0);
        }
    }
    return A;
}

static sparse_err_t s217_large_scale_preconditioner(const void *ctx, idx_t n, const double *r,
                                                    double *z) {
    int *calls = (int *)ctx;
    (*calls)++;
    for (idx_t i = 0; i < n; i++)
        z[i] = 1e200 * r[i];
    return SPARSE_OK;
}

static SparseMatrix *s217_cg_postupdate_matrix(void) {
    SparseMatrix *A = sparse_create(2, 2);
    if (!A)
        return NULL;
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 1, 0x1p-40);
    sparse_insert(A, 1, 0, 0x1p-40);
    sparse_insert(A, 1, 1, 1.0);
    return A;
}

static sparse_err_t s217_cg_postupdate_preconditioner(const void *ctx, idx_t n, const double *r,
                                                      double *z) {
    int *calls = (int *)ctx;
    (*calls)++;
    if (n != 2)
        return SPARSE_ERR_SHAPE;
    z[0] = r[0];
    z[1] = 0x1p1000 * r[1];
    return SPARSE_OK;
}

#include "test_cg_contract_helpers.h"
#include "test_cg_handle_helpers.h"
#include "test_cg_scale_mf_helpers.h"

static void test_cg_2x2_spd(void) {
    SparseMatrix *A = sparse_create(2, 2);
    sparse_insert(A, 0, 0, 4.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 1, 0, 1.0);
    sparse_insert(A, 1, 1, 3.0);

    /* Exact solution: A*x = b → x = A^{-1}*b
     * A^{-1} = (1/11)*[[3, -1], [-1, 4]]
     * b = [1, 2] → x = (1/11)*[1, 7] = [1/11, 7/11] */
    double b[2] = {1.0, 2.0};
    double x[2] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-12, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_NEAR(x[0], 1.0 / 11.0, 1e-12);
    ASSERT_NEAR(x[1], 7.0 / 11.0, 1e-12);
    ASSERT_TRUE(result.iterations <= 2); /* n=2, CG converges in ≤ n steps */

    sparse_free(A);
}

static void test_cg_3x3_tridiag(void) {
    SparseMatrix *A = build_spd_tridiag(3, 4.0, -1.0);

    /* Use x_exact = [1, 2, 3], compute b = A*x_exact */
    double x_exact[3] = {1.0, 2.0, 3.0};
    double b[3], x[3] = {0.0, 0.0, 0.0};
    compute_rhs(A, x_exact, b);

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-12, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.iterations <= 3); /* CG converges in ≤ n steps on SPD */
    for (int i = 0; i < 3; i++)
        ASSERT_NEAR(x[i], x_exact[i], 1e-10);

    sparse_free(A);
}

static void test_cg_identity(void) {
    idx_t n = 5;
    SparseMatrix *A = build_identity(n);

    double b[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double x[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.iterations <= 1);
    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x[i], b[i], 1e-14);

    sparse_free(A);
}

static void test_cg_zero_rhs(void) {
    SparseMatrix *A = build_spd_tridiag(4, 4.0, -1.0);

    double b[4] = {0.0, 0.0, 0.0, 0.0};
    double x[4] = {1.0, 1.0, 1.0, 1.0}; /* nonzero initial guess */
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, NULL, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    for (int i = 0; i < 4; i++)
        ASSERT_NEAR(x[i], 0.0, 1e-15);

    sparse_free(A);
}

static void test_cg_default_opts(void) {
    SparseMatrix *A = build_spd_tridiag(3, 4.0, -1.0);
    double x_exact[3] = {1.0, -1.0, 0.5};
    double b[3], x[3] = {0.0, 0.0, 0.0};
    compute_rhs(A, x_exact, b);

    sparse_iter_result_t result;
    ASSERT_ERR(sparse_solve_cg(A, b, x, NULL, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    for (int i = 0; i < 3; i++)
        ASSERT_NEAR(x[i], x_exact[i], 1e-10);

    sparse_free(A);
}

static void test_cg_laplacian_2d(void) {
    idx_t m = 5;
    idx_t n = m * m; /* 25×25 */
    SparseMatrix *A = build_laplacian_2d(m);

    /* x_exact = [1, 2, ..., n] */
    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x = calloc((size_t)n, sizeof(double));

    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.residual_norm < 1e-10);

    double rel_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);
    ASSERT_TRUE(rel_res < 1e-10);

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_initial_guess(void) {
    SparseMatrix *A = build_spd_tridiag(10, 4.0, -1.0);
    idx_t n = 10;

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x_zero = calloc((size_t)n, sizeof(double));
    double *x_close = malloc((size_t)n * sizeof(double));

    /* Slightly perturbed initial guess */
    for (idx_t i = 0; i < n; i++)
        x_close[i] = x_exact[i] + 0.01;

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result_zero, result_close;

    sparse_solve_cg(A, b, x_zero, &opts, NULL, NULL, &result_zero);
    sparse_solve_cg(A, b, x_close, &opts, NULL, NULL, &result_close);

    ASSERT_TRUE(result_zero.converged);
    ASSERT_TRUE(result_close.converged);
    /* Close guess should need fewer iterations */
    ASSERT_TRUE(result_close.iterations <= result_zero.iterations);

    free(x_exact);
    free(b);
    free(x_zero);
    free(x_close);
    sparse_free(A);
}

static void test_cg_1x1(void) {
    SparseMatrix *A = sparse_create(1, 1);
    sparse_insert(A, 0, 0, 5.0);

    double b[1] = {10.0};
    double x[1] = {0.0};
    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_NEAR(x[0], 2.0, 1e-14);
    ASSERT_TRUE(result.iterations <= 1);

    sparse_free(A);
}

static void test_cg_diagonal(void) {
    idx_t n = 6;
    SparseMatrix *A = sparse_create(n, n);
    double diag_vals[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    for (idx_t i = 0; i < n; i++)
        sparse_insert(A, i, i, diag_vals[i]);

    /* x_exact = [6, 5, 4, 3, 2, 1], b = diag * x_exact */
    double x_exact[6] = {6.0, 5.0, 4.0, 3.0, 2.0, 1.0};
    double b[6], x[6] = {0};
    compute_rhs(A, x_exact, b);

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    /* Diagonal matrix: CG converges in 1 iteration (all eigenvalues distinct
       but CG on diagonal is effectively direct) */
    ASSERT_TRUE(result.iterations <= n);
    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x[i], x_exact[i], 1e-12);

    sparse_free(A);
}

static void test_cg_large_tridiag(void) {
    idx_t n = 50;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);

    double *x_exact = NULL;
    double *b = NULL;
    double scale = 0.1;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sin_scale, &scale, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x = calloc((size_t)n, sizeof(double));

    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-12, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.residual_norm < 1e-12);

    double rel_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);
    ASSERT_TRUE(rel_res < 1e-10);

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_max_iter_exceeded(void) {
    idx_t n = 20;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x = calloc((size_t)n, sizeof(double));

    /* Only allow 2 iterations on a 20×20 system — not enough */
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_NOT_CONVERGED);
    ASSERT_FALSE(result.converged);
    ASSERT_EQ(result.iterations, 2);
    ASSERT_TRUE(result.residual_norm > 1e-14); /* not converged yet */

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_exact_initial_guess(void) {
    SparseMatrix *A = build_spd_tridiag(5, 4.0, -1.0);
    idx_t n = 5;

    double x_exact[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double b[5];
    double x[5];
    compute_rhs(A, x_exact, b);

    /* Start from the exact solution */
    for (idx_t i = 0; i < n; i++)
        x[i] = x_exact[i];

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 0);

    sparse_free(A);
}

static void test_cg_diagonal_preconditioner(void) {
    idx_t n = 20;
    /* Build a poorly scaled SPD tridiagonal: diag varies from 2 to 40 */
    SparseMatrix *A = sparse_create(n, n);
    double *diag_inv = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++) {
        double d = 2.0 + 2.0 * (double)i; /* 2, 4, 6, ..., 40 */
        sparse_insert(A, i, i, d);
        if (i > 0)
            sparse_insert(A, i, i - 1, -1.0);
        if (i < n - 1)
            sparse_insert(A, i, i + 1, -1.0);
        diag_inv[i] = 1.0 / d;
    }

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        free(diag_inv);
        sparse_free(A);
        return;
    }

    diag_precond_t pc = {.diag_inv = diag_inv, .n = n};
    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-10, .verbose = 0};

    /* Solve without preconditioner */
    double *x_unprec = calloc((size_t)n, sizeof(double));
    sparse_iter_result_t result_unprec;
    sparse_solve_cg(A, b, x_unprec, &opts, NULL, NULL, &result_unprec);

    /* Solve with diagonal preconditioner */
    double *x_prec = calloc((size_t)n, sizeof(double));
    sparse_iter_result_t result_prec;
    sparse_solve_cg(A, b, x_prec, &opts, diag_precond_apply, &pc, &result_prec);

    ASSERT_TRUE(result_unprec.converged);
    ASSERT_TRUE(result_prec.converged);

    /* Preconditioned should converge in fewer iterations on this
       poorly scaled system */
    ASSERT_TRUE(result_prec.iterations <= result_unprec.iterations);

    /* Both should produce correct solutions */
    for (idx_t i = 0; i < n; i++) {
        ASSERT_NEAR(x_unprec[i], x_exact[i], 1e-8);
        ASSERT_NEAR(x_prec[i], x_exact[i], 1e-8);
    }

    free(diag_inv);
    free(x_exact);
    free(b);
    free(x_unprec);
    free(x_prec);
    sparse_free(A);
}

static void test_cg_precond_laplacian(void) {
    idx_t m = 6;
    idx_t n = m * m; /* 36×36 */
    SparseMatrix *A = build_laplacian_2d(m);

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }

    /* Diagonal preconditioner: diag(A) = 4 for all entries */
    double *diag_inv = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++)
        diag_inv[i] = 0.25; /* 1/4 */
    diag_precond_t pc = {.diag_inv = diag_inv, .n = n};

    sparse_iter_opts_t opts = {.max_iter = 300, .tol = 1e-10, .verbose = 0};

    double *x = calloc((size_t)n, sizeof(double));
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, diag_precond_apply, &pc, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.residual_norm < 1e-10);

    double rel_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);
    ASSERT_TRUE(rel_res < 1e-8);

    free(diag_inv);
    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_nos4(void) {
    SparseMatrix *A = NULL;
    sparse_err_t err = sparse_load_mm(&A, SS_DIR "/nos4.mtx");
    ASSERT_ERR(err, SPARSE_OK);
    ASSERT_NOT_NULL(A);

    idx_t n = sparse_rows(A);
    ASSERT_EQ(n, 100);

    /* Generate RHS from known solution x_exact = [1, 2, ..., n] */
    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x = calloc((size_t)n, sizeof(double));

    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    double rel_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);
    printf("    nos4: CG iters=%d, rel_res=%.3e\n", (int)result.iterations, rel_res);
    ASSERT_TRUE(rel_res < 1e-8);

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_bcsstk04(void) {
    SparseMatrix *A = NULL;
    sparse_err_t err = sparse_load_mm(&A, SS_DIR "/bcsstk04.mtx");
    ASSERT_ERR(err, SPARSE_OK);
    ASSERT_NOT_NULL(A);

    idx_t n = sparse_rows(A);
    ASSERT_EQ(n, 132);

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }
    double *x = calloc((size_t)n, sizeof(double));

    sparse_iter_opts_t opts = {.max_iter = 1000, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    double rel_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);
    printf("    bcsstk04: CG iters=%d, rel_res=%.3e\n", (int)result.iterations, rel_res);
    ASSERT_TRUE(rel_res < 1e-8);

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_suitesparse_initial_guess(void) {
    SparseMatrix *A = NULL;
    sparse_load_mm(&A, SS_DIR "/nos4.mtx");
    idx_t n = sparse_rows(A);

    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }

    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-10, .verbose = 0};

    /* Solve from x_0 = 0 */
    double *x_zero = calloc((size_t)n, sizeof(double));
    sparse_iter_result_t result_zero;
    sparse_solve_cg(A, b, x_zero, &opts, NULL, NULL, &result_zero);

    /* Solve from x_0 close to solution (perturbed by 1%) */
    double *x_near = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++)
        x_near[i] = x_exact[i] * 1.01;
    sparse_iter_result_t result_near;
    sparse_solve_cg(A, b, x_near, &opts, NULL, NULL, &result_near);

    ASSERT_TRUE(result_zero.converged);
    ASSERT_TRUE(result_near.converged);
    ASSERT_TRUE(result_near.iterations <= result_zero.iterations);
    printf("    nos4 initial guess: zero=%d iters, near=%d iters\n", (int)result_zero.iterations,
           (int)result_near.iterations);

    free(x_exact);
    free(b);
    free(x_zero);
    free(x_near);
    sparse_free(A);
}

static void test_cg_tight_tolerance(void) {
    idx_t n = 30;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);
    double *x_exact = NULL;
    double *b = NULL;
    double scale = 0.2;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sin_scale, &scale, &x_exact, &b)) {
        sparse_free(A);
        return;
    }

    /* Tight tolerance */
    double *x_tight = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts_tight = {.max_iter = 200, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t result_tight;
    sparse_solve_cg(A, b, x_tight, &opts_tight, NULL, NULL, &result_tight);

    /* Loose tolerance */
    double *x_loose = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts_loose = {.max_iter = 200, .tol = 1e-4, .verbose = 0};
    sparse_iter_result_t result_loose;
    sparse_solve_cg(A, b, x_loose, &opts_loose, NULL, NULL, &result_loose);

    ASSERT_TRUE(result_tight.converged);
    ASSERT_TRUE(result_loose.converged);
    /* Tight tolerance should require more iterations */
    ASSERT_TRUE(result_tight.iterations >= result_loose.iterations);
    /* Tight tolerance should produce smaller residual */
    ASSERT_TRUE(result_tight.residual_norm <= result_loose.residual_norm + 1e-16);

    free(x_exact);
    free(b);
    free(x_tight);
    free(x_loose);
    sparse_free(A);
}

static void test_cg_loose_tolerance(void) {
    idx_t n = 50;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);
    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }

    double *x = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-4, .verbose = 0};
    sparse_iter_result_t result;

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.residual_norm < 1e-4);
    /* With loose tolerance, should converge much faster than n iterations */
    ASSERT_TRUE(result.iterations < n);

    free(x_exact);
    free(b);
    free(x);
    sparse_free(A);
}

static void test_cg_residual_accuracy(void) {
    idx_t n = 15;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);
    double *x_exact = NULL;
    double *b = NULL;
    if (!require_iterative_exact_rhs(A, n, iter_exact_rhs_sequential, NULL, &x_exact, &b)) {
        sparse_free(A);
        return;
    }

    /* Run CG with different max_iter limits and verify residual decreases */
    double prev_residual = 1e30;
    for (idx_t max_it = 1; max_it <= n; max_it++) {
        double *x = calloc((size_t)n, sizeof(double));
        sparse_iter_opts_t opts = {.max_iter = max_it, .tol = 1e-15, .verbose = 0};
        sparse_iter_result_t result;
        sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);

        /* Independently compute the actual relative residual */
        double actual_res = tf_relative_residual_l2(A, b, x, n, HUGE_VAL);

        /* The reported residual should be close to the actual one */
        ASSERT_NEAR(result.residual_norm, actual_res, 1e-6);

        /* More iterations should give better (or equal) residual */
        ASSERT_TRUE(actual_res <= prev_residual + 1e-14);
        prev_residual = actual_res;

        free(x);
        if (actual_res < 1e-12)
            break;
    }

    ASSERT_TRUE(prev_residual < 1e-10);

    free(x_exact);
    free(b);
    sparse_free(A);
}

static void test_cg_nonsymmetric_behavior(void) {
    /* Non-symmetric 3×3 matrix */
    SparseMatrix *A = sparse_create(3, 3);
    sparse_insert(A, 0, 0, 4.0);
    sparse_insert(A, 0, 1, 1.0);
    sparse_insert(A, 1, 0, 2.0); /* asymmetric: A(1,0)=2 != A(0,1)=1 */
    sparse_insert(A, 1, 1, 3.0);
    sparse_insert(A, 2, 2, 5.0);

    double b[3] = {5.0, 5.0, 5.0};
    double x[3] = {0.0, 0.0, 0.0};
    /* Give it few iterations — it may or may not converge */
    sparse_iter_opts_t opts = {.max_iter = 50, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    /* We don't check the return code — just verify it doesn't crash */
    sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);
    /* Result should have valid fields regardless */
    ASSERT_TRUE(result.iterations >= 0);
    ASSERT_TRUE(result.residual_norm >= 0.0);

    sparse_free(A);
}

static void test_cg_indefinite_behavior(void) {
    /* Symmetric but indefinite: eigenvalues are 3 and -1 */
    SparseMatrix *A = sparse_create(2, 2);
    sparse_insert(A, 0, 0, 1.0);
    sparse_insert(A, 0, 1, 2.0);
    sparse_insert(A, 1, 0, 2.0);
    sparse_insert(A, 1, 1, 1.0);

    double b[2] = {1.0, 1.0};
    double x[2] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 50, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;

    /* Should not crash — may return NOT_CONVERGED or breakdown */
    sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);
    ASSERT_TRUE(result.iterations >= 0);

    sparse_free(A);
}

static void test_cg_vs_cholesky_tridiag(void) {
    idx_t n = 20;
    double *x_exact = malloc((size_t)n * sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++)
        x_exact[i] = sin((double)(i + 1) * 0.3);

    /* CG solve */
    SparseMatrix *A_cg = build_spd_tridiag(n, 4.0, -1.0);
    compute_rhs(A_cg, x_exact, b);
    double *x_cg = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-12, .verbose = 0};
    sparse_iter_result_t result_cg;
    sparse_solve_cg(A_cg, b, x_cg, &opts, NULL, NULL, &result_cg);

    /* Cholesky solve */
    SparseMatrix *A_chol = build_spd_tridiag(n, 4.0, -1.0);
    double *x_chol = malloc((size_t)n * sizeof(double));
    sparse_cholesky_factor(A_chol);
    sparse_cholesky_solve(A_chol, b, x_chol);

    ASSERT_TRUE(result_cg.converged);

    /* Both should produce comparable solutions */
    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x_cg[i], x_chol[i], 1e-8);

    /* Both should be close to exact solution */
    for (idx_t i = 0; i < n; i++) {
        ASSERT_NEAR(x_cg[i], x_exact[i], 1e-10);
        ASSERT_NEAR(x_chol[i], x_exact[i], 1e-10);
    }

    free(x_exact);
    free(b);
    free(x_cg);
    free(x_chol);
    sparse_free(A_cg);
    sparse_free(A_chol);
}

static void test_cg_vs_cholesky_nos4(void) {
    SparseMatrix *A_cg = NULL;
    SparseMatrix *A_chol = NULL;
    sparse_load_mm(&A_cg, SS_DIR "/nos4.mtx");
    sparse_load_mm(&A_chol, SS_DIR "/nos4.mtx");

    idx_t n = sparse_rows(A_cg);
    double *x_exact = malloc((size_t)n * sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++)
        x_exact[i] = (double)(i + 1);
    compute_rhs(A_cg, x_exact, b);

    /* CG solve */
    double *x_cg = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result_cg;
    sparse_solve_cg(A_cg, b, x_cg, &opts, NULL, NULL, &result_cg);

    /* Cholesky solve */
    double *x_chol = malloc((size_t)n * sizeof(double));
    sparse_cholesky_factor(A_chol);
    sparse_cholesky_solve(A_chol, b, x_chol);

    double res_cg = tf_relative_residual_l2(A_cg, b, x_cg, n, HUGE_VAL);
    double res_chol = tf_relative_residual_l2(A_cg, b, x_chol, n, HUGE_VAL);

    printf("    nos4: CG res=%.3e (%d iters), Cholesky res=%.3e\n", res_cg,
           (int)result_cg.iterations, res_chol);

    ASSERT_TRUE(result_cg.converged);
    ASSERT_TRUE(res_cg < 1e-8);
    ASSERT_TRUE(res_chol < 1e-8);

    /* CG and Cholesky solutions should be close */
    double maxdiff = 0.0;
    for (idx_t i = 0; i < n; i++) {
        double diff = fabs(x_cg[i] - x_chol[i]);
        if (diff > maxdiff)
            maxdiff = diff;
    }
    printf("    nos4: CG vs Cholesky max |diff| = %.3e\n", maxdiff);
    ASSERT_TRUE(maxdiff < 1e-6);

    free(x_exact);
    free(b);
    free(x_cg);
    free(x_chol);
    sparse_free(A_cg);
    sparse_free(A_chol);
}

static void test_cg_vs_cholesky_bcsstk04(void) {
    SparseMatrix *A_cg = NULL;
    SparseMatrix *A_chol = NULL;
    sparse_load_mm(&A_cg, SS_DIR "/bcsstk04.mtx");
    sparse_load_mm(&A_chol, SS_DIR "/bcsstk04.mtx");

    idx_t n = sparse_rows(A_cg);
    double *x_exact = malloc((size_t)n * sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    for (idx_t i = 0; i < n; i++)
        x_exact[i] = (double)(i + 1);
    compute_rhs(A_cg, x_exact, b);

    /* CG solve */
    double *x_cg = calloc((size_t)n, sizeof(double));
    sparse_iter_opts_t opts = {.max_iter = 1000, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result_cg;
    sparse_solve_cg(A_cg, b, x_cg, &opts, NULL, NULL, &result_cg);

    /* Cholesky solve */
    double *x_chol = malloc((size_t)n * sizeof(double));
    sparse_cholesky_factor(A_chol);
    sparse_cholesky_solve(A_chol, b, x_chol);

    double res_cg = tf_relative_residual_l2(A_cg, b, x_cg, n, HUGE_VAL);
    double res_chol = tf_relative_residual_l2(A_cg, b, x_chol, n, HUGE_VAL);

    printf("    bcsstk04: CG res=%.3e (%d iters), Cholesky res=%.3e\n", res_cg,
           (int)result_cg.iterations, res_chol);

    ASSERT_TRUE(result_cg.converged);
    ASSERT_TRUE(res_cg < 1e-4); /* bcsstk04 is ill-conditioned */
    ASSERT_TRUE(res_chol < 1e-4);

    free(x_exact);
    free(b);
    free(x_cg);
    free(x_chol);
    sparse_free(A_cg);
    sparse_free(A_chol);
}

static void test_cg_verbose_mode(void) {
    SparseMatrix *A = build_spd_tridiag(5, 4.0, -1.0);
    idx_t n = 5;
    double x_exact[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double b[5], x[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    compute_rhs(A, x_exact, b);

    /* Redirect stderr to /dev/null to suppress verbose output in test,
     * but verify it doesn't crash.  Uses POSIX dup/dup2 on the
     * underlying file descriptor — the C standard doesn't guarantee
     * `stderr` is a modifiable lvalue (MSVC defines it as a macro
     * returning an rvalue; some libcs make it an opaque function-call
     * expression even on POSIX).  Suppression skipped on Windows;
     * verbose output is accepted as harmless test-log noise there. */
    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-10, .verbose = 1};
    sparse_iter_result_t result;

#ifndef _WIN32
    fflush(stderr);
    int stderr_fd = fileno(stderr);
    int saved_stderr_fd = (stderr_fd >= 0) ? dup(stderr_fd) : -1;
    int null_fd = open("/dev/null", O_WRONLY);
    if (null_fd >= 0) {
        /* Only redirect if we have a valid stderr fd to dup2 onto;
         * otherwise (stderr already closed) we still close null_fd
         * to avoid leaking the descriptor.  dup2 failure also has to
         * close null_fd. */
        if (stderr_fd >= 0 && dup2(null_fd, stderr_fd) < 0) {
            /* dup2 failed — leave stderr untouched, fall through to close. */
        }
        close(null_fd);
    }
#endif

    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

#ifndef _WIN32
    fflush(stderr);
    if (saved_stderr_fd >= 0 && stderr_fd >= 0) {
        dup2(saved_stderr_fd, stderr_fd);
        close(saved_stderr_fd);
    }
#endif

    /* Verify solution is still correct despite verbose output */
    for (int i = 0; i < (int)n; i++)
        ASSERT_NEAR(x[i], x_exact[i], 1e-10);

    sparse_free(A);
}

static void test_cg_null_inputs(void) {
    SparseMatrix *A = build_spd_tridiag(3, 4.0, -1.0);
    double b[3] = {1.0, 2.0, 3.0};
    double x[3] = {0.0, 0.0, 0.0};

    ASSERT_ERR(sparse_solve_cg(NULL, b, x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_solve_cg(A, NULL, x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_solve_cg(A, b, NULL, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);

    sparse_free(A);
}

static void test_cg_nonsquare(void) {
    SparseMatrix *A = sparse_create(3, 4);
    sparse_insert(A, 0, 0, 1.0);

    double b[3] = {1.0, 0.0, 0.0};
    double x[4] = {0.0};

    ASSERT_ERR(sparse_solve_cg(A, b, x, NULL, NULL, NULL, NULL), SPARSE_ERR_SHAPE);
    sparse_free(A);
}

static void test_cg_result_struct(void) {
    SparseMatrix *A = build_spd_tridiag(5, 4.0, -1.0);
    idx_t n = 5;

    double x_exact[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double b[5], x[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    compute_rhs(A, x_exact, b);

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result = {.iterations = -1, .residual_norm = -1.0, .converged = -1};

    sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);

    ASSERT_TRUE(result.iterations >= 0);
    ASSERT_TRUE(result.iterations <= n);
    ASSERT_TRUE(result.residual_norm >= 0.0);
    ASSERT_TRUE(result.residual_norm < 1e-10);
    ASSERT_TRUE(result.converged == 1);

    sparse_free(A);
}

static void test_cg_null_result(void) {
    SparseMatrix *A = build_spd_tridiag(3, 4.0, -1.0);
    double x_exact[3] = {1.0, 2.0, 3.0};
    double b[3], x[3] = {0.0, 0.0, 0.0};
    compute_rhs(A, x_exact, b);

    /* Should not crash with NULL result */
    ASSERT_ERR(sparse_solve_cg(A, b, x, NULL, NULL, NULL, NULL), SPARSE_OK);

    sparse_free(A);
}

static void test_cg_mf_basic(void) {
    idx_t n = 20;
    SparseMatrix *A = build_spd_tridiag(n, 4.0, -1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double *b = malloc((size_t)n * sizeof(double));
    double *x_cg = calloc((size_t)n, sizeof(double));
    double *x_mf = calloc((size_t)n, sizeof(double));
    ASSERT_NOT_NULL(b);
    ASSERT_NOT_NULL(x_cg);
    ASSERT_NOT_NULL(x_mf);
    if (!b || !x_cg || !x_mf) {
        free(b);
        free(x_cg);
        free(x_mf);
        sparse_free(A);
        return;
    }
    fill_sequential_rhs(b, n);

    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-12, .verbose = 0};
    sparse_iter_result_t res_cg = {0}, res_mf = {0};

    sparse_err_t err_cg = sparse_solve_cg(A, b, x_cg, &opts, NULL, NULL, &res_cg);
    sparse_err_t err_mf =
        sparse_solve_cg_mf(sparse_matvec_cb, A, n, b, x_mf, &opts, NULL, NULL, &res_mf);
    ASSERT_ERR(err_cg, SPARSE_OK);
    ASSERT_ERR(err_mf, SPARSE_OK);

    printf("    CG_mf basic: cg=%d iters, mf=%d iters\n", (int)res_cg.iterations,
           (int)res_mf.iterations);
    ASSERT_TRUE(res_cg.converged);
    ASSERT_TRUE(res_mf.converged);
    ASSERT_EQ(res_cg.iterations, res_mf.iterations);

    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x_cg[i], x_mf[i], 1e-12);

    free(b);
    free(x_cg);
    free(x_mf);
    sparse_free(A);
}

static void test_cg_mf_diagonal(void) {
    idx_t n = 10;
    double diag_vals[10];
    for (idx_t i = 0; i < n; i++)
        diag_vals[i] = (double)(i + 1);
    diag_op_t op = {.n = n, .diag = diag_vals};

    double b[10], x[10];
    for (idx_t i = 0; i < n; i++) {
        b[i] = diag_vals[i] * 2.0; /* solution should be x = 2 */
        x[i] = 0.0;
    }

    sparse_iter_opts_t opts = {.max_iter = 100, .tol = 1e-14, .verbose = 0};
    sparse_iter_result_t res = {0};
    ASSERT_ERR(sparse_solve_cg_mf(diag_matvec, &op, n, b, x, &opts, NULL, NULL, &res), SPARSE_OK);
    ASSERT_TRUE(res.converged);

    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x[i], 2.0, 1e-12);
}

static void test_cg_mf_null(void) {
    double b[1] = {1.0}, x[1] = {0.0};
    ASSERT_ERR(sparse_solve_cg_mf(NULL, NULL, 1, b, x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
}

static void test_cg_mf_nos4(void) {
    SparseMatrix *A = NULL;
    sparse_err_t lerr = sparse_load_mm(&A, SS_DIR "/nos4.mtx");
    ASSERT_ERR(lerr, SPARSE_OK);
    if (lerr != SPARSE_OK || !A)
        return;
    idx_t n = sparse_rows(A);

    double *b = malloc((size_t)n * sizeof(double));
    double *x_cg = calloc((size_t)n, sizeof(double));
    double *x_mf = calloc((size_t)n, sizeof(double));
    ASSERT_NOT_NULL(b);
    ASSERT_NOT_NULL(x_cg);
    ASSERT_NOT_NULL(x_mf);
    if (!b || !x_cg || !x_mf) {
        free(b);
        free(x_cg);
        free(x_mf);
        sparse_free(A);
        return;
    }
    fill_sequential_rhs(b, n);

    sparse_iter_opts_t opts = {.max_iter = 500, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t res_cg = {0}, res_mf = {0};

    sparse_err_t err_cg = sparse_solve_cg(A, b, x_cg, &opts, NULL, NULL, &res_cg);
    sparse_err_t err_mf =
        sparse_solve_cg_mf(sparse_matvec_cb, A, n, b, x_mf, &opts, NULL, NULL, &res_mf);
    ASSERT_ERR(err_cg, SPARSE_OK);
    ASSERT_ERR(err_mf, SPARSE_OK);

    printf("    CG_mf nos4: cg=%d iters, mf=%d iters\n", (int)res_cg.iterations,
           (int)res_mf.iterations);
    ASSERT_TRUE(res_cg.converged);
    ASSERT_TRUE(res_mf.converged);
    ASSERT_EQ(res_cg.iterations, res_mf.iterations);

    double max_diff = 0.0;
    for (idx_t i = 0; i < n; i++) {
        double d = fabs(x_cg[i] - x_mf[i]);
        if (d > max_diff)
            max_diff = d;
    }
    ASSERT_TRUE(max_diff < 1e-10);

    free(b);
    free(x_cg);
    free(x_mf);
    sparse_free(A);
}

static void test_s217_cg_tiny_rhs_not_false_success(void) {
    SparseMatrix *A = build_identity(2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double control_b[] = {2.0, -3.0}, control_x[] = {0.0, 0.0};
    double tiny_b[] = {1e-200, -2e-200}, tiny_x[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 5, .tol = 1e-10};
    sparse_iter_result_t control_result = {0}, tiny_result = {0};
    sparse_err_t control_err =
        sparse_solve_cg(A, control_b, control_x, &opts, NULL, NULL, &control_result);
    sparse_err_t tiny_err = sparse_solve_cg(A, tiny_b, tiny_x, &opts, NULL, NULL, &tiny_result);
    double tiny_rel =
        hypot(tiny_b[0] - tiny_x[0], tiny_b[1] - tiny_x[1]) / hypot(tiny_b[0], tiny_b[1]);
    sparse_free(A);

    ASSERT_ERR(control_err, SPARSE_OK);
    ASSERT_TRUE(control_result.converged && fabs(control_x[0] - 2.0) < 1e-12 &&
                fabs(control_x[1] + 3.0) < 1e-12);
    printf("    s217 CG tiny RHS: status=%d converged=%d true_rel=%.17g\n", (int)tiny_err,
           tiny_result.converged, tiny_rel);
    ASSERT_TRUE(tiny_err == SPARSE_OK || tiny_err == SPARSE_ERR_NOT_CONVERGED ||
                tiny_err == SPARSE_ERR_NUMERIC);
    if (tiny_err == SPARSE_OK)
        ASSERT_TRUE(tiny_result.converged && isfinite(tiny_rel) && tiny_rel <= opts.tol);
    else
        ASSERT_FALSE(tiny_result.converged);
}

static void test_s217_cg_nonfinite_computed_residual(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    sparse_insert(A, 0, 0, 1e308);
    sparse_insert(A, 1, 1, 1.0);
    double b[] = {1.0, 1.0}, x[] = {2.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 1, .tol = 1e-10};
    sparse_iter_result_t result = {.converged = 1};
    sparse_err_t err = sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);
    sparse_free(A);
    printf("    s217 CG overflowed initial residual: status=%d\n", (int)err);
    ASSERT_ERR(err, SPARSE_ERR_NUMERIC);
    ASSERT_FALSE(result.converged);
}

static void test_s217_cg_nonfinite_initial_guess_precedes_zero_rhs(void) {
    SparseMatrix *A = build_identity(2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {0.0, 0.0}, x[] = {NAN, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {.converged = 1};
    sparse_err_t err = sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result);
    sparse_free(A);
    printf("    s217 CG nonfinite initial guess with zero RHS: status=%d\n", (int)err);
    ASSERT_ERR(err, SPARSE_ERR_BADARG);
    ASSERT_FALSE(result.converged);
}

static void test_s217_cg_initial_convergence_skips_recurrence(void) {
    SparseMatrix *A = build_identity(1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {1e100}, x[] = {1e100 * (1.0 - 1e-12)};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, s217_large_scale_preconditioner, &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 0);
    sparse_free(A);
}

static void test_s217_cg_mf_initial_convergence_skips_recurrence(void) {
    SparseMatrix *A = build_identity(1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {1e100}, x[] = {1e100 * (1.0 - 1e-12)};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_solve_cg_mf(sparse_matvec_cb, A, 1, b, x, &opts,
                                  s217_large_scale_preconditioner, &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 0);
    sparse_free(A);
}

static void test_s217_cg_postupdate_convergence_skips_recurrence(void) {
    SparseMatrix *A = s217_cg_postupdate_matrix();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {0x1p60, 0.0}, x[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, s217_cg_postupdate_preconditioner, &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 1);
    sparse_free(A);
}

static void test_s217_cg_mf_postupdate_convergence_skips_recurrence(void) {
    SparseMatrix *A = s217_cg_postupdate_matrix();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {0x1p60, 0.0}, x[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_solve_cg_mf(sparse_matvec_cb, A, 2, b, x, &opts,
                                  s217_cg_postupdate_preconditioner, &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 1);
    sparse_free(A);
}

#include "test_cg_frozen_invariants.h"

int main(void) {
    TEST_SUITE_BEGIN("Scalar CG Contract");
    RUN_TEST(test_s217_cg_tiny_rhs_not_false_success);
    RUN_TEST(test_s217_cg_nonfinite_computed_residual);
    RUN_TEST(test_s217_cg_nonfinite_initial_guess_precedes_zero_rhs);
    RUN_TEST(test_s217_cg_initial_convergence_skips_recurrence);
    RUN_TEST(test_s217_cg_mf_initial_convergence_skips_recurrence);
    RUN_TEST(test_s217_cg_postupdate_convergence_skips_recurrence);
    RUN_TEST(test_s217_cg_mf_postupdate_convergence_skips_recurrence);
    RUN_TEST(test_cg_assembled_contract_oracle);
    RUN_TEST(test_cg_assembled_contract_oracle_rejects_mutations);
    RUN_TEST(test_cg_day4_extreme_scale_initial_and_budget_ordering);
    RUN_TEST(test_cg_day4_postupdate_and_subnormal_ordering);
    RUN_TEST(test_cg_day4_postupdate_metric_failure_retains_completed_step);
    RUN_TEST(test_cg_day4_preconditioner_classification_probe);
    RUN_TEST(test_cg_day5_shared_option_validation);
    RUN_TEST(test_cg_day6_assembled_initial_recurrence_classification);
    RUN_TEST(test_cg_day6_assembled_completed_step_terminals);
    RUN_TEST(test_cg_day7_mf_initial_recurrence_classification);
    RUN_TEST(test_cg_day7_mf_completed_step_terminals);
    RUN_TEST(test_cg_day7_mf_callback_error_propagation);
    RUN_TEST(test_cg_day7_assembled_mf_differential);
    RUN_TEST(test_cg_2x2_spd);
    RUN_TEST(test_cg_3x3_tridiag);
    RUN_TEST(test_cg_identity);
    RUN_TEST(test_cg_zero_rhs);
    RUN_TEST(test_cg_default_opts);
    RUN_TEST(test_cg_laplacian_2d);
    RUN_TEST(test_cg_initial_guess);
    RUN_TEST(test_cg_1x1);
    RUN_TEST(test_cg_diagonal);
    RUN_TEST(test_cg_large_tridiag);
    RUN_TEST(test_cg_max_iter_exceeded);
    RUN_TEST(test_cg_exact_initial_guess);
    RUN_TEST(test_cg_diagonal_preconditioner);
    RUN_TEST(test_cg_precond_laplacian);
    RUN_TEST(test_cg_nos4);
    RUN_TEST(test_cg_bcsstk04);
    RUN_TEST(test_cg_suitesparse_initial_guess);
    RUN_TEST(test_cg_tight_tolerance);
    RUN_TEST(test_cg_loose_tolerance);
    RUN_TEST(test_cg_residual_accuracy);
    RUN_TEST(test_cg_nonsymmetric_behavior);
    RUN_TEST(test_cg_indefinite_behavior);
    RUN_TEST(test_cg_vs_cholesky_tridiag);
    RUN_TEST(test_cg_vs_cholesky_nos4);
    RUN_TEST(test_cg_vs_cholesky_bcsstk04);
    RUN_TEST(test_cg_verbose_mode);
    RUN_TEST(test_cg_null_inputs);
    RUN_TEST(test_cg_nonsquare);
    RUN_TEST(test_cg_result_struct);
    RUN_TEST(test_cg_null_result);
    RUN_TEST(test_cg_public_handle_validation_reuse_and_on_demand);
    RUN_TEST(test_cg_handle_workspace_allocation_failure_recovers);
    RUN_TEST(test_cg_day9_prepare_capacity_growth_and_failure_recovery);
    RUN_TEST(test_cg_day9_reuse_after_all_terminal_classes);
    RUN_TEST(test_cg_day9_underprepared_growth_and_dimension_alternation);
    RUN_TEST(test_cg_day10_one_shot_allocation_boundaries_retry_cleanly);
    RUN_TEST(test_cg_day10_reentrant_callback_and_context_isolation);
    RUN_TEST(test_cg_mf_basic);
    RUN_TEST(test_cg_mf_diagonal);
    RUN_TEST(test_cg_mf_null);
    RUN_TEST(test_cg_mf_nos4);
    RUN_TEST(test_s232_frozen_scalar_contract_corpus);
    RUN_TEST(test_s232_frozen_oracle_nonfinite_control);
    RUN_TEST(test_s232_cg_mf_allocation_failures_retry_with_borrowed_contexts);
    RUN_TEST(test_s232_cg_prepared_handle_stagnation_failure_preserves_workspace);
    TEST_SUITE_END();
}
