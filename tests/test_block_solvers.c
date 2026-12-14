#include "sparse_ilu.h"
#include "sparse_iterative.h"
#include "sparse_matrix.h"
#include "sparse_types.h"
#include "sparse_vector.h"
#include "test_framework.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_cg_block_contract_helpers.h"

/* ═══════════════════════════════════════════════════════════════════════
 * Helpers
 * ═══════════════════════════════════════════════════════════════════════ */

/* Build n×n SPD tridiagonal: diag=4, off-diag=-1 */
static SparseMatrix *make_spd_tridiag(idx_t n) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < n; i++) {
        sparse_insert(A, i, i, 4.0);
        if (i > 0)
            sparse_insert(A, i, i - 1, -1.0);
        if (i < n - 1)
            sparse_insert(A, i, i + 1, -1.0);
    }
    return A;
}

/* Compute ||A*x - b||_inf */
static double residual_inf(const SparseMatrix *A, const double *x, const double *b, idx_t n) {
    double *r = malloc((size_t)n * sizeof(double));
    if (!r)
        return HUGE_VAL;
    sparse_matvec(A, x, r);
    double mx = 0.0;
    for (idx_t i = 0; i < n; i++) {
        double d = fabs(r[i] - b[i]);
        if (d > mx)
            mx = d;
    }
    free(r);
    return mx;
}

/* ═══════════════════════════════════════════════════════════════════════
 * sparse_matvec_block tests
 * ═══════════════════════════════════════════════════════════════════════ */

static void test_matvec_block_matches_single(void) {
    idx_t n = 6;
    idx_t nrhs = 3;
    SparseMatrix *A = make_spd_tridiag(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double X[18]; /* 6×3 */
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            X[i + n * k] = (double)(i + 1) * (double)(k + 1);

    double Y_block[18], y_single[6];
    ASSERT_ERR(sparse_matvec_block(A, X, nrhs, Y_block), SPARSE_OK);

    /* Verify each column matches sparse_matvec */
    for (idx_t k = 0; k < nrhs; k++) {
        sparse_matvec(A, &X[n * k], y_single);
        for (idx_t i = 0; i < n; i++)
            ASSERT_NEAR(Y_block[i + n * k], y_single[i], 1e-14);
    }

    sparse_free(A);
}

static void test_matvec_block_null(void) {
    SparseMatrix *A = make_spd_tridiag(3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double x = 0, y = 0;
    ASSERT_ERR(sparse_matvec_block(NULL, &x, 1, &y), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_matvec_block(A, NULL, 1, &y), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_matvec_block(A, &x, 1, NULL), SPARSE_ERR_NULL);
    /* nrhs=0 is OK */
    ASSERT_ERR(sparse_matvec_block(A, &x, 0, &y), SPARSE_OK);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Block CG tests
 * ═══════════════════════════════════════════════════════════════════════ */

/* Test: Block CG with 3 RHS matches single-RHS CG */
static void test_block_cg_3rhs(void) {
    idx_t n = 10;
    idx_t nrhs = 3;
    SparseMatrix *A = make_spd_tridiag(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double B[30], X_block[30], x_single[10];
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = (double)(i + 1) * (double)(k + 1);

    /* Zero initial guess */
    memset(X_block, 0, sizeof(X_block));

    sparse_iter_opts_t opts = {.max_iter = 1000, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_cg_solve_block(A, B, nrhs, X_block, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    /* Verify each column matches single-RHS CG */
    for (idx_t k = 0; k < nrhs; k++) {
        memset(x_single, 0, sizeof(x_single));
        ASSERT_ERR(sparse_solve_cg(A, &B[n * k], x_single, &opts, NULL, NULL, NULL), SPARSE_OK);

        for (idx_t i = 0; i < n; i++)
            ASSERT_NEAR(X_block[i + n * k], x_single[i], 1e-8);
    }

    sparse_free(A);
}

static void test_s217_block_cg_nonfinite_column(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1.0), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 1, 1, 1.0), SPARSE_OK);
    double B[] = {1.0, -1.0, NAN, 2.0};
    double X[] = {0.0, 0.0, 0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {.converged = 1};
    sparse_err_t err = sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result);
    sparse_free(A);
    printf("    s217 block CG nonfinite second column: status=%d\n", (int)err);
    ASSERT_ERR(err, SPARSE_ERR_BADARG);
    ASSERT_FALSE(result.converged);
}

static void test_s217_block_cg_computed_numeric_failure(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1e308), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 1, 1, 1.0), SPARSE_OK);
    double B[2] = {1.0, 1.0}, X[2] = {2.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 1, .tol = 1e-10};
    sparse_iter_result_t result = {.converged = 1};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 1, X, &opts, NULL, NULL, &result), SPARSE_ERR_NUMERIC);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(isnan(result.residual_norm));
    sparse_free(A);
}

static void test_s229_block_cg_nonfinite_tolerance_badarg(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1.0), SPARSE_OK);
    double B[] = {1.0}, X[] = {0.0};
    const double invalid_tolerances[] = {NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof(invalid_tolerances) / sizeof(invalid_tolerances[0]); i++) {
        sparse_iter_opts_t opts = {.max_iter = 0, .tol = invalid_tolerances[i]};
        cg_day4_block_trace_t preconditioner_trace = {0};
        sparse_iter_result_t result = {.iterations = 9,
                                       .residual_norm = 7.0,
                                       .converged = 1,
                                       .stagnated = 1,
                                       .breakdown = 1,
                                       .residual_history_count = 9};
        ASSERT_ERR(sparse_cg_solve_block(A, B, 1, X, &opts, cg_day4_block_identity_preconditioner,
                                         &preconditioner_trace, &result),
                   SPARSE_ERR_BADARG);
        ASSERT_EQ(preconditioner_trace.calls, 0);
        ASSERT_NEAR(X[0], 0.0, 0.0);
    }
    sparse_free(A);
}

static sparse_err_t s217_block_large_scale_preconditioner(const void *ctx, idx_t n, const double *r,
                                                          double *z) {
    int *calls = (int *)ctx;
    (*calls)++;
    for (idx_t i = 0; i < n; i++)
        z[i] = 1e200 * r[i];
    return SPARSE_OK;
}

static void test_s217_block_cg_initial_convergence_skips_recurrence(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1.0), SPARSE_OK);
    double B[] = {1e100, 1e-100}, X[] = {1e100 * (1.0 - 1e-12), 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, s217_block_large_scale_preconditioner,
                                     &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 1);
    ASSERT_NEAR(X[1], B[1], 0.0);
    sparse_free(A);
}

static sparse_err_t s217_block_postupdate_preconditioner(const void *ctx, idx_t n, const double *r,
                                                         double *z) {
    int *calls = (int *)ctx;
    (*calls)++;
    if (n != 2)
        return SPARSE_ERR_SHAPE;
    z[0] = r[0];
    z[1] = 0x1p1000 * r[1];
    return SPARSE_OK;
}

static void test_s217_block_cg_postupdate_convergence_skips_recurrence(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1.0), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 0, 1, 0x1p-40), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 1, 0, 0x1p-40), SPARSE_OK);
    ASSERT_ERR(sparse_insert(A, 1, 1, 1.0), SPARSE_OK);
    double B[] = {0x1p60, 0.0}, X[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    int calls = 0;
    ASSERT_ERR(sparse_cg_solve_block(A, B, 1, X, &opts, s217_block_postupdate_preconditioner,
                                     &calls, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_EQ(calls, 1);
    sparse_free(A);
}

/* Test: Residual check for all columns */
static void test_block_cg_residuals(void) {
    idx_t n = 15;
    idx_t nrhs = 4;
    SparseMatrix *A = make_spd_tridiag(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double *B = malloc((size_t)n * (size_t)nrhs * sizeof(double));
    double *X = calloc((size_t)n * (size_t)nrhs, sizeof(double));
    ASSERT_NOT_NULL(B);
    ASSERT_NOT_NULL(X);
    if (!B || !X) {
        free(B);
        free(X);
        sparse_free(A);
        return;
    }

    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = sin((double)(i + k * n));

    sparse_iter_opts_t opts = {.max_iter = 2000, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_cg_solve_block(A, B, nrhs, X, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    /* Check residual for each column */
    for (idx_t k = 0; k < nrhs; k++) {
        double res = residual_inf(A, &X[n * k], &B[n * k], n);
        ASSERT_TRUE(res < 1e-8);
    }

    free(B);
    free(X);
    sparse_free(A);
}

/* Test: Iteration count similar to single-RHS */
static void test_block_cg_iteration_count(void) {
    idx_t n = 20;
    idx_t nrhs = 2;
    SparseMatrix *A = make_spd_tridiag(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double B[40], X_block[40];
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = (double)(i + 1);
    memset(X_block, 0, sizeof(X_block));

    sparse_iter_opts_t opts = {.max_iter = 1000, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t block_result, single_result;

    ASSERT_ERR(sparse_cg_solve_block(A, B, nrhs, X_block, &opts, NULL, NULL, &block_result),
               SPARSE_OK);

    /* Single-RHS for comparison */
    double x_single[20];
    memset(x_single, 0, sizeof(x_single));
    ASSERT_ERR(sparse_solve_cg(A, B, x_single, &opts, NULL, NULL, &single_result), SPARSE_OK);

    /* Block CG should converge in similar number of iterations */
    printf("    block_cg iters=%d  single_cg iters=%d\n", (int)block_result.iterations,
           (int)single_result.iterations);
    /* Allow up to 2x iterations (block may be slightly different) */
    ASSERT_TRUE(block_result.iterations <= 2 * single_result.iterations + 5);

    sparse_free(A);
}

/* Test: nrhs=1 matches single CG */
static void test_block_cg_single_rhs(void) {
    idx_t n = 8;
    SparseMatrix *A = make_spd_tridiag(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double b[8], x_block[8], x_single[8];
    for (idx_t i = 0; i < n; i++)
        b[i] = (double)(i + 1);
    memset(x_block, 0, sizeof(x_block));
    memset(x_single, 0, sizeof(x_single));

    sparse_iter_opts_t opts = {.max_iter = 1000, .tol = 1e-10, .verbose = 0};
    ASSERT_ERR(sparse_cg_solve_block(A, b, 1, x_block, &opts, NULL, NULL, NULL), SPARSE_OK);
    ASSERT_ERR(sparse_solve_cg(A, b, x_single, &opts, NULL, NULL, NULL), SPARSE_OK);

    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x_block[i], x_single[i], 1e-10);

    sparse_free(A);
}

/* Test: Null args */
static void test_block_cg_null(void) {
    SparseMatrix *A = make_spd_tridiag(3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b = 0, x = 0;
    ASSERT_ERR(sparse_cg_solve_block(NULL, &b, 1, &x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_cg_solve_block(A, NULL, 1, &x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_cg_solve_block(A, &b, 1, NULL, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    sparse_free(A);
}

/* Test: nrhs=0 returns OK */
static void test_block_cg_nrhs_zero(void) {
    SparseMatrix *A = make_spd_tridiag(3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double dummy = 0;
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_cg_solve_block(A, &dummy, 0, &dummy, NULL, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Block GMRES tests
 * ═══════════════════════════════════════════════════════════════════════ */

/* Build n×n unsymmetric diag-dominant matrix */
static SparseMatrix *make_unsymmetric(idx_t n) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < n; i++) {
        sparse_insert(A, i, i, (double)(n + 1));
        if (i > 0)
            sparse_insert(A, i, i - 1, -1.0);
        if (i < n - 1)
            sparse_insert(A, i, i + 1, -2.0); /* asymmetric: -2 above, -1 below */
    }
    return A;
}

/* Test: Block GMRES with 3 RHS on unsymmetric matrix */
static void test_block_gmres_3rhs(void) {
    idx_t n = 10;
    idx_t nrhs = 3;
    SparseMatrix *A = make_unsymmetric(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double B[30], X_block[30], x_single[10];
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = (double)(i + 1) * (double)(k + 1);
    memset(X_block, 0, sizeof(X_block));

    sparse_gmres_opts_t opts = {
        .max_iter = 500, .restart = 30, .tol = 1e-10, .verbose = 0, .precond_side = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_gmres_solve_block(A, B, nrhs, X_block, &opts, NULL, NULL, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);

    /* Verify each column matches single-RHS GMRES */
    for (idx_t k = 0; k < nrhs; k++) {
        memset(x_single, 0, sizeof(x_single));
        ASSERT_ERR(sparse_solve_gmres(A, &B[n * k], x_single, &opts, NULL, NULL, NULL), SPARSE_OK);
        for (idx_t i = 0; i < n; i++)
            ASSERT_NEAR(X_block[i + n * k], x_single[i], 1e-8);
    }

    sparse_free(A);
}

/* Test: Block GMRES with single RHS matches single GMRES */
static void test_block_gmres_single_rhs(void) {
    idx_t n = 8;
    SparseMatrix *A = make_unsymmetric(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double b[8], x_block[8], x_single[8];
    for (idx_t i = 0; i < n; i++)
        b[i] = (double)(i + 1);
    memset(x_block, 0, sizeof(x_block));
    memset(x_single, 0, sizeof(x_single));

    sparse_gmres_opts_t opts = {
        .max_iter = 500, .restart = 30, .tol = 1e-10, .verbose = 0, .precond_side = 0};
    ASSERT_ERR(sparse_gmres_solve_block(A, b, 1, x_block, &opts, NULL, NULL, NULL), SPARSE_OK);
    ASSERT_ERR(sparse_solve_gmres(A, b, x_single, &opts, NULL, NULL, NULL), SPARSE_OK);

    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x_block[i], x_single[i], 1e-10);

    sparse_free(A);
}

/* Test: Block GMRES residual check */
static void test_block_gmres_residuals(void) {
    idx_t n = 15;
    idx_t nrhs = 4;
    SparseMatrix *A = make_unsymmetric(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double *B = malloc((size_t)n * (size_t)nrhs * sizeof(double));
    double *X = calloc((size_t)n * (size_t)nrhs, sizeof(double));
    ASSERT_NOT_NULL(B);
    ASSERT_NOT_NULL(X);
    if (!B || !X) {
        free(B);
        free(X);
        sparse_free(A);
        return;
    }

    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = sin((double)(i + k * n));

    sparse_gmres_opts_t opts = {
        .max_iter = 1000, .restart = 30, .tol = 1e-10, .verbose = 0, .precond_side = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_gmres_solve_block(A, B, nrhs, X, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    for (idx_t k = 0; k < nrhs; k++) {
        double res = residual_inf(A, &X[n * k], &B[n * k], n);
        ASSERT_TRUE(res < 1e-8);
    }

    free(B);
    free(X);
    sparse_free(A);
}

/* Test: Preconditioned block GMRES with ILU(0) */
static void test_block_gmres_preconditioned(void) {
    idx_t n = 10;
    idx_t nrhs = 2;
    SparseMatrix *A = make_unsymmetric(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    /* Factor ILU(0) preconditioner */
    sparse_ilu_t ilu;
    sparse_err_t ilu_err = sparse_ilu_factor(A, &ilu);
    ASSERT_ERR(ilu_err, SPARSE_OK);
    if (ilu_err != SPARSE_OK) {
        sparse_free(A);
        return;
    }

    double B[20], X[20];
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = (double)(i + 1);
    memset(X, 0, sizeof(X));

    sparse_gmres_opts_t opts = {
        .max_iter = 500, .restart = 30, .tol = 1e-10, .verbose = 0, .precond_side = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_gmres_solve_block(A, B, nrhs, X, &opts, sparse_ilu_precond, &ilu, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);

    for (idx_t k = 0; k < nrhs; k++) {
        double res = residual_inf(A, &X[n * k], &B[n * k], n);
        ASSERT_TRUE(res < 1e-8);
    }

    sparse_ilu_free(&ilu);
    sparse_free(A);
}

/* Test: Block GMRES null args */
static void test_block_gmres_null(void) {
    SparseMatrix *A = make_unsymmetric(3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b = 0, x = 0;
    ASSERT_ERR(sparse_gmres_solve_block(NULL, &b, 1, &x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_gmres_solve_block(A, NULL, 1, &x, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_gmres_solve_block(A, &b, 1, NULL, NULL, NULL, NULL, NULL), SPARSE_ERR_NULL);
    sparse_free(A);
}

/* Test: Block GMRES nrhs=0 */
static void test_block_gmres_nrhs_zero(void) {
    SparseMatrix *A = make_unsymmetric(3);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double dummy = 0;
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_gmres_solve_block(A, &dummy, 0, &dummy, NULL, NULL, NULL, &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    sparse_free(A);
}

/* Test: Block GMRES with restart — convergence on harder system */
static void test_block_gmres_restart(void) {
    /* Larger unsymmetric system that may need restart */
    idx_t n = 30;
    idx_t nrhs = 2;
    SparseMatrix *A = make_unsymmetric(n);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double *B = malloc((size_t)n * (size_t)nrhs * sizeof(double));
    double *X = calloc((size_t)n * (size_t)nrhs, sizeof(double));
    ASSERT_NOT_NULL(B);
    ASSERT_NOT_NULL(X);
    if (!B || !X) {
        free(B);
        free(X);
        sparse_free(A);
        return;
    }

    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            B[i + n * k] = (double)(i + 1);

    /* Small restart to force restart cycles */
    sparse_gmres_opts_t opts = {
        .max_iter = 500, .restart = 10, .tol = 1e-10, .verbose = 0, .precond_side = 0};
    sparse_iter_result_t result;
    ASSERT_ERR(sparse_gmres_solve_block(A, B, nrhs, X, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_TRUE(result.converged);

    for (idx_t k = 0; k < nrhs; k++) {
        double res = residual_inf(A, &X[n * k], &B[n * k], n);
        ASSERT_TRUE(res < 1e-8);
    }

    free(B);
    free(X);
    sparse_free(A);
}

/* ═══════════════════════════════════════════════════════════════════════ */

int main(void) {
    TEST_SUITE_BEGIN("Block Solvers (CG + GMRES)");

    /* Block SpMV */
    RUN_TEST(test_matvec_block_null);
    RUN_TEST(test_matvec_block_matches_single);

    /* Block CG */
    RUN_TEST(test_block_cg_null);
    RUN_TEST(test_block_cg_nrhs_zero);
    RUN_TEST(test_block_cg_single_rhs);
    RUN_TEST(test_block_cg_3rhs);
    RUN_TEST(test_s217_block_cg_nonfinite_column);
    RUN_TEST(test_s217_block_cg_computed_numeric_failure);
    RUN_TEST(test_s229_block_cg_nonfinite_tolerance_badarg);
    RUN_TEST(test_s217_block_cg_initial_convergence_skips_recurrence);
    RUN_TEST(test_s217_block_cg_postupdate_convergence_skips_recurrence);
    RUN_TEST(test_cg_day4_block_mixed_initial_and_budget);
    RUN_TEST(test_cg_day4_block_partial_breakdown_preserves_good_column);
    RUN_TEST(test_cg_day4_block_frozen_contract_discrepancy_probe);
    RUN_TEST(test_cg_day4_block_preconditioner_classification_probe);
    RUN_TEST(test_cg_day4_block_partial_numeric_failure_preserves_productive_step);
    RUN_TEST(test_cg_day4_block_metric_failure_retains_completed_step);
    RUN_TEST(test_cg_day5_block_aggregation_oracle_rejects_mutations);
    RUN_TEST(test_cg_day8_block_observability_and_stagnation);
    RUN_TEST(test_cg_day8_block_cancellation_retains_completed_state);
    RUN_TEST(test_cg_day8_block_late_recurrence_classification);
    RUN_TEST(test_cg_day8_block_matches_independent_scalar_columns);
    RUN_TEST(test_cg_day8_zero_rhs_count_validation_precedence);
    RUN_TEST(test_cg_day10_block_allocation_boundaries_retry_cleanly);
    RUN_TEST(test_block_cg_residuals);
    RUN_TEST(test_block_cg_iteration_count);

    /* Block GMRES */
    RUN_TEST(test_block_gmres_null);
    RUN_TEST(test_block_gmres_nrhs_zero);
    RUN_TEST(test_block_gmres_single_rhs);
    RUN_TEST(test_block_gmres_3rhs);
    RUN_TEST(test_block_gmres_residuals);
    RUN_TEST(test_block_gmres_preconditioned);
    RUN_TEST(test_block_gmres_restart);

    TEST_SUITE_END();
}
