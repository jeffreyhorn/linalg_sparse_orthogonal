#ifndef TEST_MINRES_HANDLE_REUSE_HELPERS_H
#define TEST_MINRES_HANDLE_REUSE_HELPERS_H

#include "sparse_iterative_workspace_internal.h"
#include <float.h>

typedef enum {
    MINRES_DAY8_PRECOND_NAN,
    MINRES_DAY8_PRECOND_ERROR,
} minres_day8_precond_mode_t;

typedef struct {
    minres_day8_precond_mode_t mode;
    idx_t calls;
} minres_day8_precond_t;

typedef struct {
    idx_t calls;
    idx_t cancel_on_call;
} minres_day8_cancel_t;

static sparse_err_t minres_day8_preconditioner(const void *ctx, idx_t n, const double *r,
                                               double *z) {
    minres_day8_precond_t *state = (minres_day8_precond_t *)ctx;
    state->calls++;
    if (state->mode == MINRES_DAY8_PRECOND_ERROR)
        return SPARSE_ERR_IO;
    for (idx_t i = 0; i < n; i++) {
        (void)r;
        z[i] = NAN;
    }
    return SPARSE_OK;
}

static int minres_day8_cancel(const sparse_progress_t *progress, void *ctx) {
    minres_day8_cancel_t *state = (minres_day8_cancel_t *)ctx;
    (void)progress;
    state->calls++;
    return state->calls == state->cancel_on_call;
}

static SparseMatrix *minres_day8_diagonal2(void) {
    SparseMatrix *A = sparse_create(2, 2);
    if (!A)
        return NULL;
    if (sparse_insert(A, 0, 0, 1.0) != SPARSE_OK || sparse_insert(A, 1, 1, 2.0) != SPARSE_OK) {
        sparse_free(A);
        return NULL;
    }
    return A;
}

static void minres_day8_assert_storage(const sparse_iter_handle_t *handle,
                                       const sparse_iter_workspace_t *owner,
                                       const double *double_mem) {
    ASSERT_TRUE(handle->internal_state == owner);
    ASSERT_TRUE(owner->double_mem == double_mem);
    ASSERT_EQ((idx_t)owner->double_capacity, 16);
    ASSERT_EQ(owner->n_capacity, 2);
}

static void minres_day8_assert_recovery(const SparseMatrix *A, sparse_iter_handle_t *handle) {
    const double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    double history[] = {-1.0, -1.0, -1.0};
    sparse_iter_opts_t opts = {
        .max_iter = 4,
        .tol = 0x1p-40,
        .residual_history = history,
        .residual_history_len = 3,
    };
    sparse_iter_result_t result = {.iterations = 99,
                                   .residual_norm = 99.0,
                                   .converged = 0,
                                   .stagnated = 1,
                                   .residual_history_count = 99,
                                   .breakdown = 1};
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &opts, NULL, NULL, &result, handle),
               SPARSE_OK);
    ASSERT_EQ(result.iterations, 2);
    ASSERT_TRUE(result.converged);
    ASSERT_FALSE(result.stagnated);
    ASSERT_FALSE(result.breakdown);
    ASSERT_EQ(result.residual_history_count, 2);
    ASSERT_NEAR(result.residual_norm, 0.0, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(x[0], 1.0, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(x[1], 0.5, 16.0 * DBL_EPSILON);
    ASSERT_TRUE(isfinite(history[0]) && isfinite(history[1]));
    ASSERT_TRUE(history[2] == -1.0);
}

static void test_minres_day8_handle_reuse_after_terminal_classes(void) {
    SparseMatrix *A = minres_day8_diagonal2();
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 2));
    sparse_iter_workspace_t *owner = (sparse_iter_workspace_t *)handle.internal_state;
    ASSERT_NOT_NULL(owner);
    if (!owner) {
        sparse_free(A);
        return;
    }
    double *double_mem = owner->double_mem;
    ASSERT_NOT_NULL(double_mem);

    /* Successful recurrence. */
    minres_day8_assert_recovery(A, &handle);
    minres_day8_assert_storage(&handle, owner, double_mem);

    const double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    double history[] = {-1.0};
    sparse_iter_opts_t exhausted_opts = {
        .max_iter = 1,
        .tol = 0.0,
        .residual_history = history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A, b, x, &exhausted_opts, NULL, NULL, &result, &handle),
        SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_NEAR(result.residual_norm, sqrt(0.1), 16.0 * DBL_EPSILON);
    minres_day8_assert_storage(&handle, owner, double_mem);
    minres_day8_assert_recovery(A, &handle);

    SparseMatrix *zero = sparse_create(1, 1);
    ASSERT_NOT_NULL(zero);
    if (!zero) {
        sparse_iter_handle_free(&handle);
        sparse_free(A);
        return;
    }
    const double b1[] = {1.0};
    double x1[] = {0.0};
    sparse_iter_opts_t breakdown_opts = {.max_iter = 2, .tol = 0.0};
    ASSERT_ERR(sparse_solve_minres_with_handle(zero, b1, x1, &breakdown_opts, NULL, NULL, &result,
                                               &handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm == 1.0);
    minres_day8_assert_storage(&handle, owner, double_mem);
    minres_day8_assert_recovery(A, &handle);

    x[0] = x[1] = 0.0;
    minres_day8_precond_t preconditioner = {.mode = MINRES_DAY8_PRECOND_NAN};
    sparse_iter_opts_t failure_opts = {.max_iter = 2, .tol = 0.0};
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &failure_opts, minres_day8_preconditioner,
                                               &preconditioner, &result, &handle),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(preconditioner.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    minres_day8_assert_storage(&handle, owner, double_mem);
    minres_day8_assert_recovery(A, &handle);

    x[0] = x[1] = 0.0;
    minres_day8_cancel_t cancellation = {.cancel_on_call = 1};
    sparse_iter_opts_t cancellation_opts = {
        .max_iter = 2,
        .tol = 0.0,
        .progress_cb = minres_day8_cancel,
        .progress_user = &cancellation,
    };
    ASSERT_ERR(
        sparse_solve_minres_with_handle(A, b, x, &cancellation_opts, NULL, NULL, &result, &handle),
        SPARSE_ERR_CANCELLED);
    ASSERT_EQ(cancellation.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.residual_norm == 1.0);
    minres_day8_assert_storage(&handle, owner, double_mem);
    minres_day8_assert_recovery(A, &handle);

    x[0] = x[1] = 0.0;
    preconditioner = (minres_day8_precond_t){.mode = MINRES_DAY8_PRECOND_ERROR};
    ASSERT_ERR(sparse_solve_minres_with_handle(A, b, x, &failure_opts, minres_day8_preconditioner,
                                               &preconditioner, &result, &handle),
               SPARSE_ERR_IO);
    ASSERT_EQ(preconditioner.calls, 1);
    minres_day8_assert_storage(&handle, owner, double_mem);
    minres_day8_assert_recovery(A, &handle);
    minres_day8_assert_storage(&handle, owner, double_mem);

    sparse_free(zero);
    sparse_iter_handle_free(&handle);
    sparse_free(A);
}

#endif
