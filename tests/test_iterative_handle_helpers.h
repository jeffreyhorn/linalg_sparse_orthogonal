#ifndef TEST_ITERATIVE_HANDLE_HELPERS_H
#define TEST_ITERATIVE_HANDLE_HELPERS_H

#include "sparse_alloc_internal.h"
#include "sparse_iterative_workspace_internal.h"

typedef struct {
    idx_t calls;
    idx_t cancel_on_call;
} cg_day9_cancel_trace_t;

typedef struct {
    const SparseMatrix *nested_matrix;
    idx_t calls;
    idx_t nested_successes;
    int outer_trace_valid;
} cg_day10_reentrant_trace_t;

static int cg_day9_cancel_progress(const sparse_progress_t *progress, void *ctx) {
    cg_day9_cancel_trace_t *trace = (cg_day9_cancel_trace_t *)ctx;
    (void)progress;
    trace->calls++;
    return trace->calls == trace->cancel_on_call;
}

static void cg_day10_reentrant_callback(const sparse_iter_progress_t *progress, void *ctx) {
    cg_day10_reentrant_trace_t *trace = (cg_day10_reentrant_trace_t *)ctx;
    trace->calls++;
    if (!progress || strcmp(progress->solver, "CG") != 0 || progress->iteration < 0 ||
        !isfinite(progress->residual_norm))
        trace->outer_trace_valid = 0;

    const double nested_b[] = {2.0};
    double nested_x[] = {0.0};
    sparse_iter_opts_t nested_opts = {.max_iter = 2, .tol = 0x1p-40};
    sparse_iter_result_t nested_result = {0};
    sparse_err_t status = sparse_solve_cg(trace->nested_matrix, nested_b, nested_x, &nested_opts,
                                          NULL, NULL, &nested_result);
    if (status == SPARSE_OK && nested_result.converged && nested_result.iterations == 1 &&
        nested_x[0] == 2.0)
        trace->nested_successes++;
}

/* Public repeated-run CG handle: NULL validation, explicit prepare + reuse,
 * and zero-init on-demand growth should all follow the final public contract. */
static void test_cg_public_handle_validation_reuse_and_on_demand(void) {
    SparseMatrix *A = build_spd_tridiag(8, 4.0, -1.0);
    REQUIRE_OK(A ? SPARSE_OK : SPARSE_ERR_ALLOC);

    double x_exact[8];
    double b[8];
    double x1[8] = {0};
    double x2[8] = {0};
    double x3[8] = {0};
    for (idx_t i = 0; i < 8; i++)
        x_exact[i] = (double)(i + 1);
    compute_rhs(A, x_exact, b);

    sparse_iter_opts_t opts = {.max_iter = 200, .tol = 1e-10, .verbose = 0};
    sparse_iter_result_t r1 = {0}, r2 = {0}, r3 = {0};
    sparse_iter_handle_t handle = {0};
    sparse_iter_handle_t zero_handle = {0};

    ASSERT_ERR(sparse_iter_handle_prepare_cg(NULL, 8), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(NULL, 0), SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x1, &opts, NULL, NULL, &r1, NULL),
               SPARSE_ERR_NULL);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_OK);
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x1, &opts, NULL, NULL, &r1, &handle), SPARSE_OK);
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x2, &opts, NULL, NULL, &r2, &handle), SPARSE_OK);
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x3, &opts, NULL, NULL, &r3, &zero_handle),
               SPARSE_OK);

    ASSERT_TRUE(r1.converged);
    ASSERT_TRUE(r2.converged);
    ASSERT_TRUE(r3.converged);
    ASSERT_EQ(r1.iterations, r2.iterations);
    ASSERT_EQ(r1.iterations, r3.iterations);
    for (idx_t i = 0; i < 8; i++) {
        ASSERT_NEAR(x1[i], x_exact[i], 1e-10);
        ASSERT_NEAR(x2[i], x_exact[i], 1e-10);
        ASSERT_NEAR(x3[i], x_exact[i], 1e-10);
    }

    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&zero_handle);
    sparse_free(A);
}

/* Public repeated-run GMRES handle: NULL validation, explicit prepare + reuse,
 * and underprepared on-demand growth should all work under the final public
 * contract. */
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

/* Public repeated-run MINRES handle: explicit prepare + reuse should preserve
 * the same numerical behavior as the one-shot path, and an underprepared
 * handle should still grow on demand for a larger solve. */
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

static void test_cg_handle_workspace_allocation_failure_recovers(void) {
    sparse_iter_handle_t handle = {0};

    sparse_alloc_test_reset();
    sparse_alloc_test_fail_after(1);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();

    ASSERT_NOT_NULL(handle.internal_state);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_OK);
    sparse_iter_handle_free(&handle);
    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_cg_day9_prepare_capacity_growth_and_failure_recovery(void) {
    sparse_iter_handle_t handle;
    sparse_iter_handle_init(&handle);
    ASSERT_NULL(handle.internal_state);

    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 4), SPARSE_OK);
    sparse_iter_workspace_t *workspace = (sparse_iter_workspace_t *)handle.internal_state;
    ASSERT_NOT_NULL(workspace);
    if (!workspace)
        return;
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 16);
    double *capacity4_mem = workspace->double_mem;
    ASSERT_NOT_NULL(capacity4_mem);

    /* Exact-capacity and smaller prepares allocate nothing. Keeping the
     * failure armed until the first real growth proves both transitions. */
    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 4), SPARSE_OK);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 2), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_TRUE(workspace->double_mem == capacity4_mem);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_EQ(workspace->n_capacity, 4);
    ASSERT_EQ((idx_t)workspace->double_capacity, 16);
    ASSERT_TRUE(workspace->double_mem == capacity4_mem);

    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 8), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    ASSERT_TRUE(workspace->double_mem != capacity4_mem);
    double *capacity8_mem = workspace->double_mem;

    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 3), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_TRUE(workspace->double_mem == capacity8_mem);

    sparse_alloc_test_fail_after(0);
    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 12), SPARSE_ERR_ALLOC);
    sparse_alloc_test_reset();
    ASSERT_EQ(workspace->n_capacity, 8);
    ASSERT_EQ((idx_t)workspace->double_capacity, 32);
    ASSERT_TRUE(workspace->double_mem == capacity8_mem);

    ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, 12), SPARSE_OK);
    ASSERT_EQ(workspace->n_capacity, 12);
    ASSERT_EQ((idx_t)workspace->double_capacity, 48);
    ASSERT_NOT_NULL(workspace->double_mem);

    sparse_iter_handle_free(&handle);
    ASSERT_NULL(handle.internal_state);
}

static void test_cg_day9_reuse_after_all_terminal_classes(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    REQUIRE_OK(sparse_insert(A, 1, 1, 2.0));

    const double b[] = {1.0, 1.0};
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_cg(&handle, 2));
    sparse_iter_workspace_t *workspace = (sparse_iter_workspace_t *)handle.internal_state;
    ASSERT_NOT_NULL(workspace);
    if (!workspace) {
        sparse_free(A);
        return;
    }
    double *stable_mem = workspace->double_mem;

    /* Exhaustion publishes one completed update and must not poison reuse. */
    double exhausted_x[] = {0.0, 0.0};
    double exhausted_history[] = {-1.0};
    sparse_iter_opts_t exhausted_opts = {
        .max_iter = 1,
        .tol = 0x1p-50,
        .residual_history = exhausted_history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t exhausted_result = {0};
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, exhausted_x, &exhausted_opts, NULL, NULL,
                                           &exhausted_result, &handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(exhausted_result.iterations, 1);
    ASSERT_EQ(exhausted_result.residual_history_count, 1);
    ASSERT_TRUE(isfinite(exhausted_history[0]));
    ASSERT_TRUE(workspace->double_mem == stable_mem);

    const cg_day4_preconditioner_mode_t failure_modes[] = {
        CG_DAY4_PRECOND_ZERO,
        CG_DAY4_PRECOND_NEGATIVE,
        CG_DAY4_PRECOND_NONFINITE,
        CG_DAY7_PRECOND_ERROR_AFTER_FIRST,
    };
    const sparse_err_t failure_statuses[] = {
        SPARSE_ERR_NOT_CONVERGED,
        SPARSE_ERR_BADARG,
        SPARSE_ERR_NUMERIC,
        SPARSE_ERR_SHAPE,
    };
    for (size_t i = 0; i < sizeof(failure_modes) / sizeof(failure_modes[0]); i++) {
        double x[] = {0.0, 0.0};
        double history[] = {-7.0, -7.0};
        cg_day4_preconditioner_t preconditioner = {.mode = failure_modes[i]};
        sparse_iter_opts_t opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .residual_history = history,
            .residual_history_len = 2,
        };
        sparse_iter_result_t result = {.iterations = 99, .residual_history_count = 99};
        ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x, &opts, cg_day4_precondition,
                                               &preconditioner, &result, &handle),
                   failure_statuses[i]);
        ASSERT_TRUE(workspace->double_mem == stable_mem);
    }

    double cancelled_x[] = {0.0, 0.0};
    double cancelled_history[] = {-3.0, -3.0};
    cg_day9_cancel_trace_t cancel = {.cancel_on_call = 2};
    sparse_iter_opts_t cancelled_opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .residual_history = cancelled_history,
        .residual_history_len = 2,
        .progress_cb = cg_day9_cancel_progress,
        .progress_user = &cancel,
    };
    sparse_iter_result_t cancelled_result = {0};
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, cancelled_x, &cancelled_opts, NULL, NULL,
                                           &cancelled_result, &handle),
               SPARSE_ERR_CANCELLED);
    ASSERT_EQ(cancel.calls, 2);
    ASSERT_EQ(cancelled_result.iterations, 1);
    ASSERT_EQ(cancelled_result.residual_history_count, 1);
    ASSERT_TRUE(isfinite(cancelled_history[0]));
    ASSERT_TRUE(workspace->double_mem == stable_mem);

    double mf_cancelled_x[] = {0.0, 0.0};
    double mf_cancelled_history[] = {-3.0, -3.0};
    cg_day9_cancel_trace_t mf_cancel = {.cancel_on_call = 2};
    sparse_iter_opts_t mf_cancelled_opts = cancelled_opts;
    mf_cancelled_opts.residual_history = mf_cancelled_history;
    mf_cancelled_opts.progress_user = &mf_cancel;
    sparse_iter_result_t mf_cancelled_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(sparse_matvec_cb, A, 2, b, mf_cancelled_x, &mf_cancelled_opts,
                                  NULL, NULL, &mf_cancelled_result),
               SPARSE_ERR_CANCELLED);
    ASSERT_EQ(mf_cancel.calls, 2);
    ASSERT_EQ(mf_cancelled_result.iterations, 1);
    ASSERT_EQ(mf_cancelled_result.residual_history_count, 1);
    ASSERT_TRUE(isfinite(mf_cancelled_history[0]));

    /* A final known-good run uses fresh result, history, and callback contexts
     * and must reproduce the independent two-step diagonal solution. */
    double recovery_x[] = {0.0, 0.0};
    double recovery_history[] = {-5.0, -5.0, -5.0};
    cg_oracle_trace_t recovery_trace = {.progress_phase_matches = 1};
    cg_day4_preconditioner_t recovery_preconditioner = {.mode = CG_DAY4_PRECOND_POSITIVE};
    sparse_iter_opts_t recovery_opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .residual_history = recovery_history,
        .residual_history_len = 3,
        .callback = cg_oracle_callback,
        .callback_ctx = &recovery_trace,
        .progress_cb = cg_oracle_progress_callback,
        .progress_user = &recovery_trace,
    };
    sparse_iter_result_t recovery_result = {.iterations = 99,
                                            .residual_norm = 9.0,
                                            .converged = 0,
                                            .stagnated = 1,
                                            .residual_history_count = 99,
                                            .breakdown = 1};
    ASSERT_ERR(sparse_solve_cg_with_handle(A, b, recovery_x, &recovery_opts, cg_day4_precondition,
                                           &recovery_preconditioner, &recovery_result, &handle),
               SPARSE_OK);
    ASSERT_EQ(recovery_result.iterations, 2);
    ASSERT_TRUE(recovery_result.converged);
    ASSERT_FALSE(recovery_result.stagnated);
    ASSERT_FALSE(recovery_result.breakdown);
    ASSERT_EQ(recovery_result.residual_history_count, 2);
    ASSERT_EQ(recovery_trace.callback_calls, 2);
    ASSERT_EQ(recovery_trace.progress_calls, 2);
    ASSERT_TRUE(recovery_trace.progress_phase_matches);
    ASSERT_EQ(recovery_preconditioner.calls, 2);
    ASSERT_NEAR(recovery_x[0], 1.0, 1e-14);
    ASSERT_NEAR(recovery_x[1], 0.5, 1e-14);
    ASSERT_NEAR(recovery_result.residual_norm, 0.0, 1e-14);
    ASSERT_TRUE(isfinite(recovery_history[0]));
    ASSERT_TRUE(isfinite(recovery_history[1]));
    ASSERT_NEAR(recovery_history[2], -5.0, 0.0);
    ASSERT_TRUE(workspace->double_mem == stable_mem);

    sparse_iter_handle_free(&handle);
    sparse_free(A);
}

static void test_cg_day9_underprepared_growth_and_dimension_alternation(void) {
    SparseMatrix *small = build_spd_tridiag(2, 4.0, -1.0);
    SparseMatrix *large = build_spd_tridiag(5, 4.0, -1.0);
    ASSERT_NOT_NULL(small);
    ASSERT_NOT_NULL(large);
    if (!small || !large) {
        sparse_free(small);
        sparse_free(large);
        return;
    }

    const double exact_small[] = {1.0, 2.0};
    const double exact_large[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double b_small[2], b_large[5];
    compute_rhs(small, exact_small, b_small);
    compute_rhs(large, exact_large, b_large);

    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_cg(&handle, 2));
    sparse_iter_workspace_t *workspace = (sparse_iter_workspace_t *)handle.internal_state;
    ASSERT_NOT_NULL(workspace);
    if (!workspace) {
        sparse_free(small);
        sparse_free(large);
        return;
    }
    double *small_mem = workspace->double_mem;
    sparse_iter_opts_t opts = {.max_iter = 10, .tol = 1e-13};

    for (idx_t run = 0; run < 4; run++) {
        int use_large = (run == 1 || run == 3);
        SparseMatrix *A = use_large ? large : small;
        const double *b = use_large ? b_large : b_small;
        const double *expected = use_large ? exact_large : exact_small;
        idx_t n = use_large ? 5 : 2;
        double x[5] = {0.0};
        sparse_iter_result_t result = {.iterations = 99,
                                       .residual_norm = 9.0,
                                       .converged = 0,
                                       .stagnated = 1,
                                       .residual_history_count = 99,
                                       .breakdown = 1};
        ASSERT_ERR(sparse_solve_cg_with_handle(A, b, x, &opts, NULL, NULL, &result, &handle),
                   SPARSE_OK);
        ASSERT_TRUE(result.converged);
        ASSERT_FALSE(result.stagnated);
        ASSERT_FALSE(result.breakdown);
        for (idx_t i = 0; i < n; i++)
            ASSERT_NEAR(x[i], expected[i], 1e-11);
        if (run == 0)
            ASSERT_TRUE(workspace->double_mem == small_mem);
        if (run >= 1) {
            ASSERT_EQ(workspace->n_capacity, 5);
            ASSERT_EQ((idx_t)workspace->double_capacity, 20);
        }
    }

    ASSERT_TRUE(workspace->double_mem != small_mem);
    sparse_iter_handle_free(&handle);
    sparse_free(small);
    sparse_free(large);
}

static void test_cg_day10_one_shot_allocation_boundaries_retry_cleanly(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    REQUIRE_OK(sparse_insert(A, 1, 1, 2.0));

    const double b[] = {1.0, 1.0};
    const long allocation_sites = 3;
    for (long fail_site = 0; fail_site < allocation_sites; fail_site++) {
        for (idx_t repetition = 0; repetition < 4; repetition++) {
            double x_storage[] = {11.0, 0.0, 0.0, 22.0};
            double *x = &x_storage[1];
            double history[] = {-1.0, -1.0};
            sparse_iter_opts_t opts = {
                .max_iter = 4,
                .tol = 0x1p-40,
                .stagnation_window = 2,
                .residual_history = history,
                .residual_history_len = 2,
            };
            sparse_iter_result_t result = {.iterations = 77, .residual_history_count = 77};
            sparse_alloc_test_fail_after(fail_site);
            ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_ALLOC);
            sparse_alloc_test_reset();
            ASSERT_NEAR(x_storage[0], 11.0, 0.0);
            ASSERT_NEAR(x_storage[3], 22.0, 0.0);
            ASSERT_NEAR(history[0], -1.0, 0.0);
            ASSERT_NEAR(history[1], -1.0, 0.0);

            x[0] = 0.0;
            x[1] = 0.0;
            memset(&result, 0, sizeof(result));
            ASSERT_ERR(sparse_solve_cg(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
            ASSERT_TRUE(result.converged);
            ASSERT_EQ(result.iterations, 2);
            ASSERT_EQ(result.residual_history_count, 2);
            ASSERT_NEAR(x[0], 1.0, 1e-14);
            ASSERT_NEAR(x[1], 0.5, 1e-14);
        }
    }

    double probe_x[] = {0.0, 0.0};
    double probe_history[] = {-1.0, -1.0};
    sparse_iter_opts_t probe_opts = {
        .max_iter = 4,
        .tol = 0x1p-40,
        .stagnation_window = 2,
        .residual_history = probe_history,
        .residual_history_len = 2,
    };
    sparse_iter_result_t probe_result = {0};
    sparse_alloc_test_fail_after(allocation_sites);
    ASSERT_ERR(sparse_solve_cg(A, b, probe_x, &probe_opts, NULL, NULL, &probe_result), SPARSE_OK);
    sparse_alloc_test_reset();
    ASSERT_TRUE(probe_result.converged);
    ASSERT_EQ(probe_result.iterations, 2);
    ASSERT_EQ(probe_result.residual_history_count, 2);
    sparse_alloc_test_reset();
    sparse_free(A);
}

static void test_cg_day10_reentrant_callback_and_context_isolation(void) {
    SparseMatrix *outer = sparse_create(2, 2);
    SparseMatrix *nested = sparse_create(1, 1);
    ASSERT_NOT_NULL(outer);
    ASSERT_NOT_NULL(nested);
    if (!outer || !nested) {
        sparse_free(outer);
        sparse_free(nested);
        return;
    }
    REQUIRE_OK(sparse_insert(outer, 0, 0, 1.0));
    REQUIRE_OK(sparse_insert(outer, 1, 1, 2.0));
    REQUIRE_OK(sparse_insert(nested, 0, 0, 1.0));

    const double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    double history[] = {-1.0, -1.0};
    cg_day10_reentrant_trace_t verbose_trace = {
        .nested_matrix = nested,
        .outer_trace_valid = 1,
    };
    cg_oracle_trace_t progress_trace = {.progress_phase_matches = 1};
    sparse_iter_opts_t opts = {
        .max_iter = 4,
        .tol = 0x1p-40,
        .residual_history = history,
        .residual_history_len = 2,
        .callback = cg_day10_reentrant_callback,
        .callback_ctx = &verbose_trace,
        .progress_cb = cg_oracle_progress_callback,
        .progress_user = &progress_trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_solve_cg(outer, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_EQ(verbose_trace.calls, 2);
    ASSERT_EQ(verbose_trace.nested_successes, 2);
    ASSERT_TRUE(verbose_trace.outer_trace_valid);
    ASSERT_EQ(progress_trace.progress_calls, 2);
    ASSERT_EQ(progress_trace.callback_calls, 0);
    ASSERT_TRUE(progress_trace.progress_phase_matches);
    ASSERT_EQ(result.residual_history_count, 2);
    ASSERT_NEAR(x[0], 1.0, 1e-14);
    ASSERT_NEAR(x[1], 0.5, 1e-14);

    sparse_free(nested);
    sparse_free(outer);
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
