#ifndef TEST_MINRES_RECURRENCE_HELPERS_H
#define TEST_MINRES_RECURRENCE_HELPERS_H

typedef struct {
    SparseMatrix *matrix;
    idx_t verbose_calls;
    idx_t progress_calls;
    idx_t corrupt_on_verbose_call;
    sparse_err_t insert_status;
} minres_day7_trace_t;

typedef struct {
    idx_t calls;
} minres_day7_masking_precond_t;

static sparse_err_t minres_day7_masking_preconditioner(const void *ctx, idx_t n, const double *r,
                                                       double *z) {
    minres_day7_masking_precond_t *state = (minres_day7_masking_precond_t *)ctx;
    (void)r;
    state->calls++;
    if (state->calls > 1)
        return SPARSE_ERR_IO;
    for (idx_t i = 0; i < n; i++)
        z[i] = i == 0 ? 1.0 : 0.0;
    return SPARSE_OK;
}

static void minres_day7_verbose(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day7_trace_t *trace = (minres_day7_trace_t *)ctx;
    (void)progress;
    trace->verbose_calls++;
    if (trace->corrupt_on_verbose_call == trace->verbose_calls)
        trace->insert_status = sparse_insert(trace->matrix, 0, 0, NAN);
}

static int minres_day7_progress(const sparse_progress_t *progress, void *ctx) {
    minres_day7_trace_t *trace = (minres_day7_trace_t *)ctx;
    (void)progress;
    trace->progress_calls++;
    return 0;
}

static SparseMatrix *minres_day7_dense(idx_t n, const double *values) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t row = 0; row < n; row++) {
        for (idx_t col = 0; col < n; col++) {
            double value = values[(size_t)row * (size_t)n + (size_t)col];
            if (value != 0.0 && sparse_insert(A, row, col, value) != SPARSE_OK) {
                sparse_free(A);
                return NULL;
            }
        }
    }
    return A;
}

static sparse_err_t minres_day7_solve(int use_handle, const SparseMatrix *A, const double *b,
                                      double *x, const sparse_iter_opts_t *opts,
                                      sparse_iter_result_t *result, sparse_iter_handle_t *handle) {
    if (use_handle)
        return sparse_solve_minres_with_handle(A, b, x, opts, NULL, NULL, result, handle);
    return sparse_solve_minres(A, b, x, opts, NULL, NULL, result);
}

static void minres_day7_check_route(int use_handle, sparse_iter_handle_t *handle) {
    const double overflow_values[] = {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX};
    SparseMatrix *A = minres_day7_dense(2, overflow_values);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    double history[] = {-1.0, -1.0, -1.0};
    minres_day7_trace_t trace = {.matrix = A, .insert_status = SPARSE_OK};
    sparse_iter_opts_t opts = {
        .max_iter = 3,
        .tol = 0.0,
        .residual_history = history,
        .residual_history_len = 3,
        .callback = minres_day7_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day7_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(minres_day7_solve(use_handle, A, b, x, &opts, &result, handle), SPARSE_ERR_NUMERIC);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_EQ(trace.progress_calls, 1);
    ASSERT_EQ(trace.verbose_calls, 0);
    ASSERT_TRUE(x[0] == 0.0 && x[1] == 0.0);
    ASSERT_TRUE(history[0] == -1.0 && history[1] == -1.0 && history[2] == -1.0);
    sparse_free(A);

    const double diagonal_values[] = {1.0, 0.0, 0.0, 2.0};
    A = minres_day7_dense(2, diagonal_values);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    x[0] = x[1] = 0.0;
    history[0] = history[1] = history[2] = -1.0;
    trace = (minres_day7_trace_t){
        .matrix = A,
        .corrupt_on_verbose_call = 1,
        .insert_status = SPARSE_OK,
    };
    opts.max_iter = 3;
    opts.callback_ctx = &trace;
    opts.progress_user = &trace;
    ASSERT_ERR(minres_day7_solve(use_handle, A, b, x, &opts, &result, handle), SPARSE_ERR_NUMERIC);
    ASSERT_ERR(trace.insert_status, SPARSE_OK);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_EQ(trace.progress_calls, 2);
    ASSERT_EQ(trace.verbose_calls, 1);
    ASSERT_TRUE(isfinite(x[0]) && isfinite(x[1]));
    ASSERT_TRUE(isfinite(history[0]) && history[1] == -1.0 && history[2] == -1.0);

    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    x[0] = x[1] = 0.0;
    history[0] = history[1] = history[2] = -1.0;
    trace = (minres_day7_trace_t){
        .matrix = A,
        .corrupt_on_verbose_call = 1,
        .insert_status = SPARSE_OK,
    };
    opts.max_iter = 1;
    opts.callback_ctx = &trace;
    opts.progress_user = &trace;
    ASSERT_ERR(minres_day7_solve(use_handle, A, b, x, &opts, &result, handle), SPARSE_ERR_NUMERIC);
    ASSERT_ERR(trace.insert_status, SPARSE_OK);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_EQ(trace.progress_calls, 1);
    ASSERT_EQ(trace.verbose_calls, 1);

    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    x[0] = x[1] = 0.0;
    history[0] = history[1] = history[2] = -1.0;
    trace = (minres_day7_trace_t){.matrix = A, .insert_status = SPARSE_OK};
    opts.callback_ctx = &trace;
    opts.progress_user = &trace;
    ASSERT_ERR(minres_day7_solve(use_handle, A, b, x, &opts, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    double expected_residual = sqrt(0.1);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_FALSE(result.breakdown);
    ASSERT_NEAR(result.residual_norm, expected_residual, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(x[0], 0.6, 16.0 * DBL_EPSILON);
    ASSERT_NEAR(x[1], 0.6, 16.0 * DBL_EPSILON);
    ASSERT_EQ(trace.progress_calls, 1);
    ASSERT_EQ(trace.verbose_calls, 1);
    sparse_free(A);

    const double recurrence_overflow_values[] = {DBL_MAX, -DBL_MAX, -DBL_MAX, 0.0};
    A = minres_day7_dense(2, recurrence_overflow_values);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    x[0] = x[1] = 0.0;
    minres_day7_masking_precond_t masking_precond = {0};
    opts = (sparse_iter_opts_t){.max_iter = 2, .tol = 0.0};
    sparse_err_t recurrence_status =
        use_handle
            ? sparse_solve_minres_with_handle(A, b, x, &opts, minres_day7_masking_preconditioner,
                                              &masking_precond, &result, handle)
            : sparse_solve_minres(A, b, x, &opts, minres_day7_masking_preconditioner,
                                  &masking_precond, &result);
    ASSERT_ERR(recurrence_status, SPARSE_ERR_NUMERIC);
    ASSERT_EQ(masking_precond.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    sparse_free(A);

    const double zero_values[] = {0.0};
    A = minres_day7_dense(1, zero_values);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b1[] = {1.0};
    double x1[] = {0.0};
    double history1[] = {-1.0};
    trace = (minres_day7_trace_t){.matrix = A, .insert_status = SPARSE_OK};
    opts = (sparse_iter_opts_t){
        .max_iter = 2,
        .tol = 0.0,
        .residual_history = history1,
        .residual_history_len = 1,
        .callback = minres_day7_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day7_progress,
        .progress_user = &trace,
    };
    ASSERT_ERR(minres_day7_solve(use_handle, A, b1, x1, &opts, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm == 1.0);
    ASSERT_EQ(trace.progress_calls, 1);
    ASSERT_EQ(trace.verbose_calls, 0);
    ASSERT_TRUE(history1[0] == -1.0);
    sparse_free(A);
}

static void test_minres_day7_recurrence_and_final_verification(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 2));
    minres_day7_check_route(0, NULL);
    minres_day7_check_route(1, &handle);
    sparse_iter_handle_free(&handle);
}

#endif
