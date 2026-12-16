#ifndef TEST_MINRES_LIFECYCLE_HELPERS_H
#define TEST_MINRES_LIFECYCLE_HELPERS_H

#include "sparse_alloc_internal.h"

#define MINRES_DAY10_MAX_EVENTS 12

typedef struct {
    char events[MINRES_DAY10_MAX_EVENTS];
    idx_t event_count;
    idx_t progress_calls;
    idx_t verbose_calls;
    idx_t cancel_on_progress_call;
    idx_t progress_steps[MINRES_DAY10_MAX_EVENTS];
    idx_t progress_totals[MINRES_DAY10_MAX_EVENTS];
    idx_t verbose_iterations[MINRES_DAY10_MAX_EVENTS];
    double verbose_residuals[MINRES_DAY10_MAX_EVENTS];
    int phase_matches;
    int solver_matches;
    int elapsed_valid;
} minres_day10_trace_t;

typedef struct {
    const SparseMatrix *A;
    sparse_iter_handle_t *handle;
    idx_t calls;
    sparse_err_t status;
    sparse_iter_result_t result;
    double x[2];
} minres_day10_nested_t;

static SparseMatrix *minres_day10_diagonal2(double d0, double d1) {
    SparseMatrix *A = sparse_create(2, 2);
    if (!A)
        return NULL;
    if (sparse_insert(A, 0, 0, d0) != SPARSE_OK || sparse_insert(A, 1, 1, d1) != SPARSE_OK) {
        sparse_free(A);
        return NULL;
    }
    return A;
}

static void minres_day10_verbose(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day10_trace_t *trace = (minres_day10_trace_t *)ctx;
    if (trace->event_count < MINRES_DAY10_MAX_EVENTS)
        trace->events[trace->event_count] = 'V';
    trace->event_count++;
    if (trace->verbose_calls < MINRES_DAY10_MAX_EVENTS) {
        trace->verbose_iterations[trace->verbose_calls] = progress->iteration;
        trace->verbose_residuals[trace->verbose_calls] = progress->residual_norm;
    }
    if (!progress->solver || strcmp(progress->solver, "MINRES") != 0)
        trace->solver_matches = 0;
    trace->verbose_calls++;
}

static int minres_day10_progress(const sparse_progress_t *progress, void *ctx) {
    minres_day10_trace_t *trace = (minres_day10_trace_t *)ctx;
    if (trace->event_count < MINRES_DAY10_MAX_EVENTS)
        trace->events[trace->event_count] = 'P';
    trace->event_count++;
    if (trace->progress_calls < MINRES_DAY10_MAX_EVENTS) {
        trace->progress_steps[trace->progress_calls] = progress->step;
        trace->progress_totals[trace->progress_calls] = progress->total;
    }
    if (!progress->phase || strcmp(progress->phase, "minres") != 0)
        trace->phase_matches = 0;
    if (!isfinite(progress->elapsed_s) || progress->elapsed_s < 0.0)
        trace->elapsed_valid = 0;
    trace->progress_calls++;
    return trace->cancel_on_progress_call > 0 &&
           trace->progress_calls == trace->cancel_on_progress_call;
}

static void minres_day10_nested_callback(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day10_nested_t *nested = (minres_day10_nested_t *)ctx;
    (void)progress;
    nested->calls++;
    if (nested->calls != 1)
        return;
    const double b[] = {2.0, 4.0};
    sparse_iter_opts_t opts = {.max_iter = 4, .tol = 0x1p-40};
    nested->status = sparse_solve_minres_with_handle(nested->A, b, nested->x, &opts, NULL, NULL,
                                                     &nested->result, nested->handle);
}

static void test_minres_day10_block_aggregate_matches_independent_columns(void) {
    SparseMatrix *A = minres_day10_diagonal2(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const idx_t nrhs = 4;
    const double B[] = {0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0};
    const double initial_X[] = {7.0, -7.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    double scalar_X[8];
    double block_X[8];
    memcpy(scalar_X, initial_X, sizeof(scalar_X));
    memcpy(block_X, initial_X, sizeof(block_X));
    sparse_iter_opts_t opts = {.max_iter = 1, .tol = 0x1p-50};

    idx_t expected_iterations = 0;
    double expected_residual = 0.0;
    int expected_converged = 1;
    int expected_breakdown = 0;
    int expected_stagnated = 0;
    for (idx_t k = 0; k < nrhs; k++) {
        sparse_iter_result_t column = {0};
        sparse_err_t status =
            sparse_solve_minres(A, &B[2 * k], &scalar_X[2 * k], &opts, NULL, NULL, &column);
        ASSERT_TRUE(status == SPARSE_OK || status == SPARSE_ERR_NOT_CONVERGED);
        ASSERT_TRUE(isfinite(column.residual_norm));
        if (column.iterations > expected_iterations)
            expected_iterations = column.iterations;
        if (column.residual_norm > expected_residual)
            expected_residual = column.residual_norm;
        expected_converged = expected_converged && column.converged;
        expected_breakdown = expected_breakdown || column.breakdown;
        expected_stagnated = expected_stagnated || column.stagnated;
    }

    sparse_iter_result_t block = {0};
    ASSERT_ERR(sparse_minres_solve_block(A, B, nrhs, block_X, &opts, NULL, NULL, &block),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(block.iterations, expected_iterations);
    ASSERT_NEAR(block.residual_norm, expected_residual, 16.0 * DBL_EPSILON);
    ASSERT_EQ(block.converged, expected_converged);
    ASSERT_EQ(block.breakdown, expected_breakdown);
    ASSERT_EQ(block.stagnated, expected_stagnated);
    for (idx_t i = 0; i < 2 * nrhs; i++)
        ASSERT_NEAR(block_X[i], scalar_X[i], 16.0 * DBL_EPSILON);
    ASSERT_TRUE(block_X[0] == 0.0 && block_X[1] == 0.0);
    ASSERT_TRUE(block_X[2] == 1.0 && block_X[3] == 1.0);
    ASSERT_TRUE(block.residual_norm > opts.tol);

    memcpy(block_X, initial_X, sizeof(block_X));
    opts = (sparse_iter_opts_t){.max_iter = 3, .tol = 0x1p-50, .stagnation_window = 1};
    ASSERT_ERR(sparse_minres_solve_block(A, B, nrhs, block_X, &opts, NULL, NULL, &block),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(block.iterations, 1);
    ASSERT_FALSE(block.converged);
    ASSERT_TRUE(block.stagnated);
    ASSERT_NEAR(block.residual_norm, sqrt(0.1), 16.0 * DBL_EPSILON);

    sparse_free(A);
}

static void test_minres_day10_callback_history_and_cancellation_lifecycle(void) {
    SparseMatrix *A = minres_day10_diagonal2(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double b[] = {1.0, 1.0};

    double x[] = {0.0, 0.0};
    double history_storage[] = {11.0, -1.0, -1.0, -1.0, 22.0};
    minres_day10_trace_t trace = {.phase_matches = 1, .solver_matches = 1, .elapsed_valid = 1};
    sparse_iter_opts_t opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .residual_history = &history_storage[1],
        .residual_history_len = 3,
        .callback = minres_day10_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day10_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_EQ(result.iterations, 2);
    ASSERT_EQ(result.residual_history_count, 2);
    ASSERT_EQ(trace.progress_calls, 2);
    ASSERT_EQ(trace.verbose_calls, 2);
    ASSERT_EQ(trace.event_count, 4);
    ASSERT_TRUE(trace.events[0] == 'P' && trace.events[1] == 'V' && trace.events[2] == 'P' &&
                trace.events[3] == 'V');
    ASSERT_TRUE(trace.phase_matches && trace.solver_matches && trace.elapsed_valid);
    for (idx_t i = 0; i < 2; i++) {
        ASSERT_EQ(trace.progress_steps[i], i);
        ASSERT_EQ(trace.progress_totals[i], opts.max_iter);
        ASSERT_EQ(trace.verbose_iterations[i], i);
        ASSERT_TRUE(trace.verbose_residuals[i] == history_storage[1 + i]);
    }
    ASSERT_TRUE(history_storage[0] == 11.0 && history_storage[4] == 22.0);
    ASSERT_TRUE(history_storage[3] == -1.0);

    x[0] = x[1] = 0.0;
    opts = (sparse_iter_opts_t){
        .max_iter = 4, .tol = 0x1p-50, .residual_history = NULL, .residual_history_len = 3};
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_EQ(result.residual_history_count, 0);

    double zero_len_storage[] = {31.0, 32.0, 33.0};
    x[0] = x[1] = 0.0;
    opts.residual_history = &zero_len_storage[1];
    opts.residual_history_len = 0;
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_TRUE(zero_len_storage[0] == 31.0 && zero_len_storage[1] == 32.0 &&
                zero_len_storage[2] == 33.0);

    double short_storage[] = {41.0, -1.0, 42.0};
    x[0] = x[1] = 0.0;
    opts.residual_history = &short_storage[1];
    opts.residual_history_len = 1;
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_OK);
    ASSERT_EQ(result.iterations, 2);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_TRUE(isfinite(short_storage[1]));
    ASSERT_TRUE(short_storage[0] == 41.0 && short_storage[2] == 42.0);

    double cancel_history[] = {-1.0, -1.0};
    x[0] = x[1] = 0.0;
    trace = (minres_day10_trace_t){
        .cancel_on_progress_call = 1, .phase_matches = 1, .solver_matches = 1, .elapsed_valid = 1};
    opts = (sparse_iter_opts_t){.max_iter = 4,
                                .tol = 0x1p-50,
                                .residual_history = cancel_history,
                                .residual_history_len = 2,
                                .callback = minres_day10_verbose,
                                .callback_ctx = &trace,
                                .progress_cb = minres_day10_progress,
                                .progress_user = &trace};
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_CANCELLED);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_EQ(trace.event_count, 1);
    ASSERT_TRUE(trace.events[0] == 'P');
    ASSERT_TRUE(x[0] == 0.0 && x[1] == 0.0);

    x[0] = x[1] = 0.0;
    cancel_history[0] = cancel_history[1] = -1.0;
    trace = (minres_day10_trace_t){
        .cancel_on_progress_call = 2, .phase_matches = 1, .solver_matches = 1, .elapsed_valid = 1};
    opts.callback_ctx = &trace;
    opts.progress_user = &trace;
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_CANCELLED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_EQ(trace.event_count, 3);
    ASSERT_TRUE(trace.events[0] == 'P' && trace.events[1] == 'V' && trace.events[2] == 'P');
    ASSERT_TRUE(result.residual_norm == cancel_history[0]);
    ASSERT_TRUE(cancel_history[1] == -1.0);

    sparse_free(A);
}

static void test_minres_day10_one_shot_and_block_allocation_sweeps(void) {
    SparseMatrix *A = minres_day10_diagonal2(1.0, 1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double b[] = {1.0, 2.0};
    sparse_iter_opts_t opts = {.max_iter = 3, .tol = 0x1p-40, .stagnation_window = 2};

    const long scalar_allocations = 2;
    for (long fail_site = 0; fail_site < scalar_allocations; fail_site++) {
        for (idx_t repetition = 0; repetition < 3; repetition++) {
            double x_storage[] = {101.0, 0.0, 0.0, 102.0};
            double history_storage[] = {103.0, -1.0, -1.0, 104.0};
            opts.residual_history = &history_storage[1];
            opts.residual_history_len = 2;
            sparse_iter_result_t result = {0};
            sparse_alloc_test_fail_after(fail_site);
            sparse_err_t status =
                sparse_solve_minres(A, b, &x_storage[1], &opts, NULL, NULL, &result);
            sparse_alloc_test_reset();
            ASSERT_ERR(status, SPARSE_ERR_ALLOC);
            ASSERT_TRUE(x_storage[0] == 101.0 && x_storage[3] == 102.0);
            ASSERT_TRUE(x_storage[1] == 0.0 && x_storage[2] == 0.0);
            ASSERT_TRUE(history_storage[0] == 103.0 && history_storage[1] == -1.0 &&
                        history_storage[2] == -1.0 && history_storage[3] == 104.0);

            memset(&x_storage[1], 0, 2 * sizeof(double));
            memset(&result, 0, sizeof(result));
            ASSERT_ERR(sparse_solve_minres(A, b, &x_storage[1], &opts, NULL, NULL, &result),
                       SPARSE_OK);
            ASSERT_TRUE(result.converged);
            ASSERT_EQ(result.iterations, 1);
            ASSERT_NEAR(x_storage[1], b[0], 16.0 * DBL_EPSILON);
            ASSERT_NEAR(x_storage[2], b[1], 16.0 * DBL_EPSILON);
        }
    }

    double scalar_probe_x[] = {0.0, 0.0};
    double scalar_probe_history[] = {-1.0, -1.0};
    opts.residual_history = scalar_probe_history;
    opts.residual_history_len = 2;
    sparse_iter_result_t scalar_probe = {0};
    sparse_alloc_test_fail_after(scalar_allocations);
    sparse_err_t scalar_probe_status =
        sparse_solve_minres(A, b, scalar_probe_x, &opts, NULL, NULL, &scalar_probe);
    sparse_alloc_test_reset();
    ASSERT_ERR(scalar_probe_status, SPARSE_OK);
    ASSERT_TRUE(scalar_probe.converged);

    const double B[] = {1.0, 2.0, 3.0, 4.0};
    const long block_allocations = 4;
    for (long fail_site = 0; fail_site < block_allocations; fail_site++) {
        for (idx_t repetition = 0; repetition < 3; repetition++) {
            double X_storage[] = {201.0, 0.0, 0.0, 0.0, 0.0, 202.0};
            double history_storage[] = {203.0, -1.0, -1.0, 204.0};
            opts.residual_history = &history_storage[1];
            opts.residual_history_len = 2;
            sparse_iter_result_t result = {0};
            sparse_alloc_test_fail_after(fail_site);
            sparse_err_t status =
                sparse_minres_solve_block(A, B, 2, &X_storage[1], &opts, NULL, NULL, &result);
            sparse_alloc_test_reset();
            ASSERT_ERR(status, SPARSE_ERR_ALLOC);
            ASSERT_TRUE(X_storage[0] == 201.0 && X_storage[5] == 202.0);
            ASSERT_TRUE(history_storage[0] == 203.0 && history_storage[3] == 204.0);

            memset(&X_storage[1], 0, 4 * sizeof(double));
            history_storage[1] = history_storage[2] = -1.0;
            memset(&result, 0, sizeof(result));
            ASSERT_ERR(
                sparse_minres_solve_block(A, B, 2, &X_storage[1], &opts, NULL, NULL, &result),
                SPARSE_OK);
            ASSERT_TRUE(result.converged);
            ASSERT_EQ(result.iterations, 1);
            ASSERT_EQ(result.residual_history_count, 2);
            for (idx_t i = 0; i < 4; i++)
                ASSERT_NEAR(X_storage[1 + i], B[i], 16.0 * DBL_EPSILON);
        }
    }

    double block_probe_x[] = {0.0, 0.0, 0.0, 0.0};
    double block_probe_history[] = {-1.0, -1.0};
    opts.residual_history = block_probe_history;
    opts.residual_history_len = 2;
    sparse_iter_result_t block_probe = {0};
    sparse_alloc_test_fail_after(block_allocations);
    sparse_err_t block_probe_status =
        sparse_minres_solve_block(A, B, 2, block_probe_x, &opts, NULL, NULL, &block_probe);
    sparse_alloc_test_reset();
    ASSERT_ERR(block_probe_status, SPARSE_OK);
    ASSERT_TRUE(block_probe.converged);
    ASSERT_EQ(block_probe.residual_history_count, 2);
    sparse_alloc_test_reset();
    sparse_free(A);
}

static void test_minres_day10_nested_distinct_handle_reentrancy(void) {
    SparseMatrix *A = minres_day10_diagonal2(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    sparse_iter_handle_t outer_handle = {0};
    sparse_iter_handle_t inner_handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&outer_handle, 2));
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&inner_handle, 2));
    void *outer_owner = outer_handle.internal_state;
    void *inner_owner = inner_handle.internal_state;
    ASSERT_TRUE(outer_owner != inner_owner);

    minres_day10_nested_t nested = {
        .A = A,
        .handle = &inner_handle,
        .status = SPARSE_ERR_IO,
    };
    const double outer_b[] = {1.0, 0.0};
    double outer_x[] = {0.0, 0.0};
    sparse_iter_opts_t outer_opts = {
        .max_iter = 3,
        .tol = 0x1p-40,
        .callback = minres_day10_nested_callback,
        .callback_ctx = &nested,
    };
    sparse_iter_result_t outer_result = {0};
    ASSERT_ERR(sparse_solve_minres_with_handle(A, outer_b, outer_x, &outer_opts, NULL, NULL,
                                               &outer_result, &outer_handle),
               SPARSE_OK);
    ASSERT_EQ(nested.calls, 1);
    ASSERT_ERR(nested.status, SPARSE_OK);
    ASSERT_TRUE(nested.result.converged);
    ASSERT_NEAR(nested.x[0], 2.0, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(nested.x[1], 2.0, 16.0 * DBL_EPSILON);
    ASSERT_TRUE(outer_result.converged);
    ASSERT_NEAR(outer_x[0], 1.0, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(outer_x[1], 0.0, 16.0 * DBL_EPSILON);
    ASSERT_TRUE(outer_handle.internal_state == outer_owner);
    ASSERT_TRUE(inner_handle.internal_state == inner_owner);

    const double recovery_b[] = {1.0, 1.0};
    double outer_recovery_x[] = {0.0, 0.0};
    double inner_recovery_x[] = {0.0, 0.0};
    sparse_iter_opts_t recovery_opts = {.max_iter = 4, .tol = 0x1p-40};
    ASSERT_ERR(sparse_solve_minres_with_handle(A, recovery_b, outer_recovery_x, &recovery_opts,
                                               NULL, NULL, &outer_result, &outer_handle),
               SPARSE_OK);
    ASSERT_ERR(sparse_solve_minres_with_handle(A, recovery_b, inner_recovery_x, &recovery_opts,
                                               NULL, NULL, &nested.result, &inner_handle),
               SPARSE_OK);
    for (idx_t i = 0; i < 2; i++)
        ASSERT_NEAR(outer_recovery_x[i], inner_recovery_x[i], 16.0 * DBL_EPSILON);

    sparse_iter_handle_free(&inner_handle);
    sparse_iter_handle_free(&outer_handle);
    sparse_free(A);
}

#endif
