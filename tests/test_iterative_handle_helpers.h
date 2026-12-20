#ifndef TEST_ITERATIVE_HANDLE_HELPERS_H
#define TEST_ITERATIVE_HANDLE_HELPERS_H

#include "sparse_alloc_internal.h"
#include "sparse_iterative_workspace_internal.h"

static void test_gmres_public_handle_prepare_reuse_and_growth(void) {
    SparseMatrix *A_small = build_unsym_tridiag(8, 4.0, -0.5, -1.0);
    SparseMatrix *A_large = build_unsym_tridiag(12, 4.0, -0.5, -1.0);
    REQUIRE_OK((A_small && A_large) ? SPARSE_OK : SPARSE_ERR_ALLOC);

    double x_exact_small[8];
    double b_small[8];
    double x1[8] = {0};
    double x2[8] = {0};
    for (idx_t i = 0; i < 8; i++)
        x_exact_small[i] = (double)(i + 1);
    compute_rhs(A_small, x_exact_small, b_small);

    double x_exact_large[12];
    double b_large[12];
    double x3[12] = {0};
    double x4[12] = {0};
    for (idx_t i = 0; i < 12; i++)
        x_exact_large[i] = (double)(i + 1);
    compute_rhs(A_large, x_exact_large, b_large);

    sparse_gmres_opts_t opts_small = {.max_iter = 200, .restart = 6, .tol = 1e-10, .verbose = 0};
    sparse_gmres_opts_t opts_large = {.max_iter = 200, .restart = 12, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t r1 = {0}, r2 = {0}, r3 = {0}, r4 = {0};
    sparse_iter_handle_t handle = {0};
    sparse_iter_handle_t zero_handle = {0};

    ASSERT_ERR(sparse_iter_handle_prepare_gmres(NULL, 8, opts_small.restart), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(NULL, 8, 0), SPARSE_ERR_NULL);
    ASSERT_ERR(
        sparse_solve_gmres_with_handle(A_small, b_small, x1, &opts_small, NULL, NULL, &r1, NULL),
        SPARSE_ERR_NULL);

    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 8, opts_small.restart), SPARSE_OK);
    ASSERT_ERR(
        sparse_solve_gmres_with_handle(A_small, b_small, x1, &opts_small, NULL, NULL, &r1, &handle),
        SPARSE_OK);
    ASSERT_ERR(
        sparse_solve_gmres_with_handle(A_small, b_small, x2, &opts_small, NULL, NULL, &r2, &handle),
        SPARSE_OK);

    /* The same handle should grow on demand for a larger dimension / restart. */
    ASSERT_ERR(
        sparse_solve_gmres_with_handle(A_large, b_large, x3, &opts_large, NULL, NULL, &r3, &handle),
        SPARSE_OK);

    /* A zero-init handle should also grow on demand on first use. */
    ASSERT_ERR(sparse_solve_gmres_with_handle(A_large, b_large, x4, &opts_large, NULL, NULL, &r4,
                                              &zero_handle),
               SPARSE_OK);

    ASSERT_TRUE(r1.converged);
    ASSERT_TRUE(r2.converged);
    ASSERT_TRUE(r3.converged);
    ASSERT_TRUE(r4.converged);
    ASSERT_EQ(r1.iterations, r2.iterations);
    ASSERT_EQ(r3.iterations, r4.iterations);
    for (idx_t i = 0; i < 8; i++) {
        ASSERT_NEAR(x1[i], x_exact_small[i], 1e-8);
        ASSERT_NEAR(x2[i], x_exact_small[i], 1e-8);
    }
    for (idx_t i = 0; i < 12; i++) {
        ASSERT_NEAR(x3[i], x_exact_large[i], 1e-8);
        ASSERT_NEAR(x4[i], x_exact_large[i], 1e-8);
    }

    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&zero_handle);
    sparse_free(A_small);
    sparse_free(A_large);
}

static void test_minres_public_handle_prepare_reuse_and_growth(void) {
    SparseMatrix *A_small = build_spd_tridiag(8, 4.0, -1.0);
    SparseMatrix *A_large = build_spd_tridiag(12, 4.0, -1.0);
    REQUIRE_OK((A_small && A_large) ? SPARSE_OK : SPARSE_ERR_ALLOC);

    double x_exact_small[8];
    double b_small[8];
    double x1[8] = {0};
    double x2[8] = {0};
    for (idx_t i = 0; i < 8; i++)
        x_exact_small[i] = (double)(i + 1);
    compute_rhs(A_small, x_exact_small, b_small);

    double x_exact_large[12];
    double b_large[12];
    double x3[12] = {0};
    double x4[12] = {0};
    for (idx_t i = 0; i < 12; i++)
        x_exact_large[i] = (double)(i + 1);
    compute_rhs(A_large, x_exact_large, b_large);

    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t r1 = {0}, r2 = {0}, r3 = {0}, r4 = {0};
    sparse_iter_handle_t handle = {0};
    sparse_iter_handle_t zero_handle = {0};

    ASSERT_ERR(sparse_iter_handle_prepare_minres(NULL, 8), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(NULL, 0), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_solve_minres_with_handle(A_small, b_small, x1, &opts, NULL, NULL, &r1, NULL),
               SPARSE_ERR_NULL);

    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_OK);
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A_small, b_small, x1, &opts, NULL, NULL, &r1, &handle),
        SPARSE_OK);
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A_small, b_small, x2, &opts, NULL, NULL, &r2, &handle),
        SPARSE_OK);

    /* The same handle should grow on demand when the later solve is larger. */
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A_large, b_large, x3, &opts, NULL, NULL, &r3, &handle),
        SPARSE_OK);

    /* A zero-init handle should also grow on demand on first use. */
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A_large, b_large, x4, &opts, NULL, NULL, &r4, &zero_handle),
        SPARSE_OK);

    ASSERT_TRUE(r1.converged);
    ASSERT_TRUE(r2.converged);
    ASSERT_TRUE(r3.converged);
    ASSERT_TRUE(r4.converged);
    ASSERT_EQ(r1.iterations, r2.iterations);
    ASSERT_EQ(r3.iterations, r4.iterations);
    for (idx_t i = 0; i < 8; i++) {
        ASSERT_NEAR(x1[i], x_exact_small[i], 1e-10);
        ASSERT_NEAR(x2[i], x_exact_small[i], 1e-10);
    }
    for (idx_t i = 0; i < 12; i++) {
        ASSERT_NEAR(x3[i], x_exact_large[i], 1e-10);
        ASSERT_NEAR(x4[i], x_exact_large[i], 1e-10);
    }

    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&zero_handle);
    sparse_free(A_small);
    sparse_free(A_large);
}

static void test_iter_handle_owner_allocation_failure_leaves_handle_empty(void) {
    sparse_iter_handle_t handle = {0};

    sparse_alloc_test_reset();
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();

    ASSERT_NULL(handle.internal_state);
    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_iter_handle_invalid_prepare_calls_do_not_publish_state(void) {
    sparse_iter_handle_t handle = {0};

    sparse_iter_handle_free(NULL);

    sparse_alloc_test_reset();
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 0), SPARSE_ERR_BADARG);
    ASSERT_NULL(handle.internal_state);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 0), SPARSE_ERR_BADARG);
    ASSERT_NULL(handle.internal_state);
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 8, 0), SPARSE_ERR_BADARG);
    ASSERT_NULL(handle.internal_state);
    sparse_alloc_test_reset();

    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 8, 4), SPARSE_OK);
    ASSERT_NOT_NULL(handle.internal_state);
    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_gmres_handle_growth_allocation_failure_preserves_existing_workspace(void) {
    sparse_iter_handle_t handle = {0};

    sparse_alloc_test_reset();
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 8, 4), SPARSE_OK);
    ASSERT_NOT_NULL(handle.internal_state);

    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 12, 6), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();

    ASSERT_NOT_NULL(handle.internal_state);
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 8, 4), SPARSE_OK);
    ASSERT_ERR(sparse_iter_handle_prepare_gmres(&handle, 12, 6), SPARSE_OK);
    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_minres_handle_growth_allocation_failure_preserves_existing_workspace(void) {
    sparse_iter_handle_t handle = {0};

    sparse_alloc_test_reset();
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_OK);
    ASSERT_NOT_NULL(handle.internal_state);

    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 12), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();

    ASSERT_NOT_NULL(handle.internal_state);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_OK);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 12), SPARSE_OK);
    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static sparse_err_t minres_day9_identity_preconditioner(const void *ctx, idx_t n, const double *r,
                                                        double *z) {
    idx_t *calls = (idx_t *)ctx;
    (*calls)++;
    for (idx_t i = 0; i < n; i++)
        z[i] = r[i];
    return SPARSE_OK;
}

static void minres_day9_run_known_solution(sparse_iter_handle_t *handle, const SparseMatrix *A,
                                           idx_t n, int preconditioned) {
    double exact[4] = {1.0, 2.0, 3.0, 4.0};
    double b[4] = {0.0, 0.0, 0.0, 0.0};
    double x[4] = {0.0, 0.0, 0.0, 0.0};
    compute_rhs(A, exact, b);
    sparse_iter_opts_t opts = {.max_iter = 20, .tol = 0x1p-40};
    sparse_iter_result_t result = {0};
    idx_t preconditioner_calls = 0;
    sparse_precond_fn preconditioner = preconditioned ? minres_day9_identity_preconditioner : NULL;
    const void *preconditioner_ctx = preconditioned ? &preconditioner_calls : NULL;
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &opts, preconditioner, preconditioner_ctx,
                                               &result, handle),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.iterations > 0 && result.iterations <= n);
    for (idx_t i = 0; i < n; i++)
        ASSERT_NEAR(x[i], exact[i], 1e-12);
    if (preconditioned)
        ASSERT_TRUE(preconditioner_calls > 0);
}

static void test_minres_day9_prepare_capacity_growth_and_failure_recovery(void) {
    sparse_iter_handle_t handle = {0};

    /* The owner allocation is the first reachable allocation boundary. */
    sparse_alloc_test_reset();
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 4), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_NULL(handle.internal_state);

    /* The workspace slab is the second initial allocation boundary. A failed
     * slab allocation may retain an empty owner, which must be retryable. */
    sparse_alloc_test_fail_after(1);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 4), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_NOT_NULL(handle.internal_state);
    sparse_iter_workspace_t *workspace = (sparse_iter_workspace_t *)handle.internal_state;
    if (!workspace)
        return;
    ASSERT_NULL(workspace->double_mem);
    ASSERT_EQ((idx_t)workspace->double_capacity, 0);
    ASSERT_EQ(workspace->n_capacity, 0);

    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 4), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    double *capacity4_mem = workspace->double_mem;
    ASSERT_NOT_NULL(capacity4_mem);

    /* Exact and smaller preparation allocate nothing. Leaving failure armed
     * proves the first real growth consumes it and leaves old state intact. */
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 4), SPARSE_OK);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 2), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    ASSERT_TRUE(workspace->double_mem == capacity4_mem);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    ASSERT_TRUE(workspace->double_mem == capacity4_mem);

    /* Same-size retry and later growth must both succeed. */
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 4), SPARSE_OK);
    ASSERT_TRUE(workspace->double_mem == capacity4_mem);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_EQ((idx_t)workspace->double_capacity, 64);
    double *capacity8_mem = workspace->double_mem;

    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 3), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_EQ((idx_t)workspace->double_capacity, 64);
    ASSERT_TRUE(workspace->double_mem == capacity8_mem);

    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 12), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_EQ((idx_t)workspace->double_capacity, 64);
    ASSERT_TRUE(workspace->double_mem == capacity8_mem);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 8), SPARSE_OK);
    ASSERT_TRUE(workspace->double_mem == capacity8_mem);
    ASSERT_ERR(sparse_iter_handle_prepare_minres(&handle, 12), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 12);
    ASSERT_EQ((idx_t)workspace->double_capacity, 96);

    sparse_iter_handle_free(NULL);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_minres_empty_handle_preflight_skips_owner_allocation(void) {
    SparseMatrix *A = build_spd_tridiag(2, 4.0, -1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_iter_handle_t handle = {0};
    double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = NAN};
    sparse_iter_result_t result = {0};

    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &opts, NULL, NULL, &result, &handle),
               SPARSE_ERR_BADARG);
    sparse_alloc_test_reset();
    ASSERT_NULL(handle.internal_state);

    b[0] = b[1] = 0.0;
    x[0] = 3.0;
    x[1] = -4.0;
    opts = (sparse_iter_opts_t){.max_iter = 2, .tol = 0x1p-40};
    result = (sparse_iter_result_t){0};
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &opts, NULL, NULL, &result, &handle),
               SPARSE_OK);
    sparse_alloc_test_reset();
    ASSERT_NULL(handle.internal_state);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.residual_norm == 0.0);
    ASSERT_TRUE(x[0] == 0.0 && x[1] == 0.0);

    sparse_free(A);
}

static void test_minres_day9_underprepared_growth_and_dimension_alternation(void) {
    SparseMatrix *one = build_spd_tridiag(1, 4.0, -1.0);
    SparseMatrix *two = build_spd_tridiag(2, 4.0, -1.0);
    SparseMatrix *four = build_spd_tridiag(4, 4.0, -1.0);
    ASSERT_NOT_NULL(one);
    ASSERT_NOT_NULL(two);
    ASSERT_NOT_NULL(four);
    if (!one || !two || !four) {
        sparse_free(one);
        sparse_free(two);
        sparse_free(four);
        return;
    }

    sparse_iter_handle_t handle;
    sparse_iter_handle_init(&handle);
    ASSERT_NULL(handle.internal_state);
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 2));
    sparse_iter_workspace_t *workspace = (sparse_iter_workspace_t *)handle.internal_state;
    ASSERT_NOT_NULL(workspace);
    if (!workspace) {
        sparse_free(one);
        sparse_free(two);
        sparse_free(four);
        return;
    }
    ASSERT_EQ(workspace->n_capacity, 2);
    ASSERT_EQ((idx_t)workspace->double_capacity, 16);

    /* An underprepared first solve grows from 8*2 to the unpreconditioned
     * 6*4 slab. Smaller solves retain the grown capacity and metadata. */
    minres_day9_run_known_solution(&handle, four, 4, 0);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 24);
    double *unpreconditioned_mem = workspace->double_mem;
    minres_day9_run_known_solution(&handle, one, 1, 0);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_TRUE(workspace->double_mem == unpreconditioned_mem);

    /* First preconditioned use grows to 8*n; alternating downward afterward
     * must allocate nothing and must not shrink n_capacity. */
    minres_day9_run_known_solution(&handle, four, 4, 1);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    double *preconditioned_mem = workspace->double_mem;
    minres_day9_run_known_solution(&handle, two, 2, 0);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_TRUE(workspace->double_mem == preconditioned_mem);
    minres_day9_run_known_solution(&handle, four, 4, 0);
    ASSERT_TRUE(workspace->double_mem == preconditioned_mem);

    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);

    /* A zero-initialized handle allocates on demand and exact-capacity reuse
     * retains the same owner and slab. */
    sparse_iter_handle_t zero_handle = {0};
    minres_day9_run_known_solution(&zero_handle, two, 2, 0);
    sparse_iter_workspace_t *zero_workspace = (sparse_iter_workspace_t *)zero_handle.internal_state;
    ASSERT_NOT_NULL(zero_workspace);
    if (zero_workspace) {
        ASSERT_EQ(zero_workspace->n_capacity, 2);
        ASSERT_EQ((idx_t)zero_workspace->double_capacity, 12);
        double *zero_mem = zero_workspace->double_mem;
        minres_day9_run_known_solution(&zero_handle, two, 2, 0);
        ASSERT_TRUE(zero_workspace->double_mem == zero_mem);
        ASSERT_EQ(zero_workspace->n_capacity, 2);
    }
    sparse_iter_handle_free(&zero_handle);
    ASSERT_NULL(zero_handle.internal_state);

    sparse_free(one);
    sparse_free(two);
    sparse_free(four);
}

#endif
