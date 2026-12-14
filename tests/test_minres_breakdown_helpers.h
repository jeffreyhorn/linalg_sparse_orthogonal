#ifndef TEST_MINRES_BREAKDOWN_HELPERS_H
#define TEST_MINRES_BREAKDOWN_HELPERS_H

#define MINRES_DAY4_MAX_N 3
#define MINRES_DAY4_MAX_TRACE 12

typedef enum {
    MINRES_DAY4_PRECOND_IDENTITY,
    MINRES_DAY4_PRECOND_ZERO,
    MINRES_DAY4_PRECOND_UNDERFLOW,
    MINRES_DAY4_PRECOND_NEGATIVE,
    MINRES_DAY4_PRECOND_NAN,
    MINRES_DAY4_PRECOND_INF,
    MINRES_DAY4_PRECOND_NUMERIC_MIDDLE,
    MINRES_DAY4_PRECOND_ERROR_MIDDLE,
    MINRES_DAY4_PRECOND_NOT_CONVERGED_MIDDLE,
} minres_day4_precond_mode_t;

typedef struct {
    minres_day4_precond_mode_t mode;
    idx_t calls;
} minres_day4_precond_ctx_t;

typedef struct {
    idx_t progress_calls;
    idx_t verbose_calls;
    idx_t cancel_step;
    idx_t cancel_call;
    double verbose_residuals[MINRES_DAY4_MAX_TRACE];
} minres_day4_trace_t;

typedef struct {
    SparseMatrix *A;
    idx_t calls;
    sparse_err_t insert_status;
} minres_day4_corrupt_ctx_t;

static sparse_err_t minres_day4_preconditioner(const void *ctx, idx_t n, const double *r,
                                               double *z) {
    minres_day4_precond_ctx_t *state = (minres_day4_precond_ctx_t *)ctx;
    state->calls++;
    if (state->mode == MINRES_DAY4_PRECOND_ERROR_MIDDLE && state->calls == 3)
        return SPARSE_ERR_IO;
    if (state->mode == MINRES_DAY4_PRECOND_NOT_CONVERGED_MIDDLE && state->calls == 3)
        return SPARSE_ERR_NOT_CONVERGED;
    for (idx_t i = 0; i < n; i++) {
        switch (state->mode) {
        case MINRES_DAY4_PRECOND_ZERO:
            z[i] = 0.0;
            break;
        case MINRES_DAY4_PRECOND_UNDERFLOW:
            z[i] = 0x1p-100 * r[i];
            break;
        case MINRES_DAY4_PRECOND_NEGATIVE:
            z[i] = -r[i];
            break;
        case MINRES_DAY4_PRECOND_NAN:
            z[i] = NAN;
            break;
        case MINRES_DAY4_PRECOND_INF:
            z[i] = INFINITY;
            break;
        case MINRES_DAY4_PRECOND_NUMERIC_MIDDLE:
            z[i] = state->calls == 3 ? NAN : r[i];
            break;
        case MINRES_DAY4_PRECOND_IDENTITY:
        case MINRES_DAY4_PRECOND_ERROR_MIDDLE:
        case MINRES_DAY4_PRECOND_NOT_CONVERGED_MIDDLE:
            z[i] = r[i];
            break;
        }
    }
    return SPARSE_OK;
}

static int minres_day4_progress(const sparse_progress_t *progress, void *ctx) {
    minres_day4_trace_t *trace = (minres_day4_trace_t *)ctx;
    trace->progress_calls++;
    return (trace->cancel_step >= 0 && progress->step == trace->cancel_step) ||
           (trace->cancel_call > 0 && trace->progress_calls == trace->cancel_call);
}

static void minres_day4_verbose(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day4_trace_t *trace = (minres_day4_trace_t *)ctx;
    if (trace->verbose_calls < MINRES_DAY4_MAX_TRACE)
        trace->verbose_residuals[trace->verbose_calls] = progress->residual_norm;
    trace->verbose_calls++;
}

static void minres_day4_corrupt_matrix(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day4_corrupt_ctx_t *state = (minres_day4_corrupt_ctx_t *)ctx;
    (void)progress;
    state->calls++;
    state->insert_status = sparse_insert(state->A, 0, 0, NAN);
}

static SparseMatrix *minres_day4_diagonal(idx_t n, const double *diagonal) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < n; i++) {
        if (diagonal[i] != 0.0 && sparse_insert(A, i, i, diagonal[i]) != SPARSE_OK) {
            sparse_free(A);
            return NULL;
        }
    }
    return A;
}

static sparse_err_t minres_day4_solve(int use_handle, const SparseMatrix *A, const double *b,
                                      double *x, const sparse_iter_opts_t *opts,
                                      sparse_precond_fn preconditioner, const void *precond_ctx,
                                      sparse_iter_result_t *result, sparse_iter_handle_t *handle) {
    if (use_handle)
        return sparse_solve_minres_with_handle(A, b, x, opts, preconditioner, precond_ctx, result,
                                               handle);
    return sparse_solve_minres(A, b, x, opts, preconditioner, precond_ctx, result);
}

static double minres_day4_diagonal_residual(idx_t n, const double *diagonal, const double *b,
                                            const double *x) {
    double residual_scale = 0.0;
    double residual_ssq = 1.0;
    double rhs_scale = 0.0;
    double rhs_ssq = 1.0;
    for (idx_t i = 0; i < n; i++) {
        /* Force the product to binary64 before subtraction.  A single
         * long-double expression is not a portable oracle: MSVC aliases
         * long double to double, while GCC and Apple Clang retain extended
         * precision and may make different contraction choices. */
        volatile double product = diagonal[i] * x[i];
        double residual = b[i] - product;
        if (!isfinite(residual) || !isfinite(b[i]))
            return NAN;
        double residual_abs = fabs(residual);
        double rhs_abs = fabs(b[i]);
        if (residual_abs != 0.0) {
            if (residual_scale < residual_abs) {
                double ratio = residual_scale / residual_abs;
                residual_ssq = 1.0 + residual_ssq * ratio * ratio;
                residual_scale = residual_abs;
            } else {
                double ratio = residual_abs / residual_scale;
                residual_ssq += ratio * ratio;
            }
        }
        if (rhs_abs != 0.0) {
            if (rhs_scale < rhs_abs) {
                double ratio = rhs_scale / rhs_abs;
                rhs_ssq = 1.0 + rhs_ssq * ratio * ratio;
                rhs_scale = rhs_abs;
            } else {
                double ratio = rhs_abs / rhs_scale;
                rhs_ssq += ratio * ratio;
            }
        }
    }
    double residual_norm = residual_scale == 0.0 ? 0.0 : residual_scale * sqrt(residual_ssq);
    double rhs_norm = rhs_scale == 0.0 ? 0.0 : rhs_scale * sqrt(rhs_ssq);
    return rhs_norm == 0.0 ? (residual_norm == 0.0 ? 0.0 : INFINITY) : residual_norm / rhs_norm;
}

static int minres_day4_close(double actual, double expected, double abs_tol, double rel_tol) {
    if (!isfinite(actual) || !isfinite(expected))
        return 0;
    double scale = fmax(fabs(actual), fabs(expected));
    return fabs(actual - expected) <= abs_tol + rel_tol * scale;
}

static void minres_day4_check_breakdown_and_scale_route(int use_handle,
                                                        sparse_iter_handle_t *handle) {
    const double identity2[] = {1.0, 1.0};
    SparseMatrix *A = minres_day4_diagonal(2, identity2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double b2[] = {1.0, 2.0};
    double x2[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 3, .tol = 0x1p-40};
    sparse_iter_result_t result = {0};
    minres_day4_precond_ctx_t precond = {.mode = MINRES_DAY4_PRECOND_ZERO};
    ASSERT_ERR(minres_day4_solve(use_handle, A, b2, x2, &opts, minres_day4_preconditioner, &precond,
                                 &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(precond.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm == 1.0);

    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_NEGATIVE};
    x2[0] = x2[1] = 0.0;
    ASSERT_ERR(minres_day4_solve(use_handle, A, b2, x2, &opts, minres_day4_preconditioner, &precond,
                                 &result, handle),
               SPARSE_ERR_BADARG);
    ASSERT_EQ(precond.calls, 1);

    minres_day4_precond_mode_t nonfinite_modes[] = {MINRES_DAY4_PRECOND_NAN,
                                                    MINRES_DAY4_PRECOND_INF};
    for (size_t mode = 0; mode < sizeof(nonfinite_modes) / sizeof(nonfinite_modes[0]); mode++) {
        precond = (minres_day4_precond_ctx_t){.mode = nonfinite_modes[mode]};
        x2[0] = x2[1] = 0.0;
        ASSERT_ERR(minres_day4_solve(use_handle, A, b2, x2, &opts, minres_day4_preconditioner,
                                     &precond, &result, handle),
                   SPARSE_ERR_NUMERIC);
        ASSERT_EQ(precond.calls, 1);
        ASSERT_EQ(result.iterations, 0);
        ASSERT_FALSE(result.converged);
        ASSERT_TRUE(isnan(result.residual_norm));
    }
    sparse_free(A);

    const double identity1[] = {1.0};
    A = minres_day4_diagonal(1, identity1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double tiny_b[] = {0x1p-500};
    double x1[] = {0.0};
    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_UNDERFLOW};
    ASSERT_ERR(minres_day4_solve(use_handle, A, tiny_b, x1, &opts, minres_day4_preconditioner,
                                 &precond, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(precond.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm == 1.0);

    sparse_iter_opts_t zero_budget = {.max_iter = 0, .tol = 0x1p-40};
    double huge_b[] = {0x1p600};
    x1[0] = 0.0;
    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_IDENTITY};
    ASSERT_ERR(minres_day4_solve(use_handle, A, huge_b, x1, &zero_budget,
                                 minres_day4_preconditioner, &precond, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(precond.calls, 0);
    ASSERT_TRUE(result.residual_norm == 1.0);
    double very_tiny_b[] = {0x1p-600};
    x1[0] = 0.0;
    ASSERT_ERR(minres_day4_solve(use_handle, A, very_tiny_b, x1, &zero_budget,
                                 minres_day4_preconditioner, &precond, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(precond.calls, 0);
    ASSERT_TRUE(result.residual_norm == 1.0);

    x1[0] = 0.0;
    opts.max_iter = 2;
    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_IDENTITY};
    ASSERT_ERR(minres_day4_solve(use_handle, A, huge_b, x1, &opts, minres_day4_preconditioner,
                                 &precond, &result, handle),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(precond.calls, 1);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    sparse_free(A);

    const double zero1[] = {0.0};
    A = minres_day4_diagonal(1, zero1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double unit_b[] = {1.0};
    x1[0] = 0.0;
    opts = (sparse_iter_opts_t){.max_iter = 4, .tol = 0x1p-50};
    result = (sparse_iter_result_t){0};
    ASSERT_ERR(minres_day4_solve(use_handle, A, unit_b, x1, &opts, NULL, NULL, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm == 1.0);
    sparse_free(A);

    const double closure_scale = 0x1p-1010;
    const double near_identity[] = {closure_scale, closure_scale * (1.0 + 0x1p-46)};
    A = minres_day4_diagonal(2, near_identity);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double equal_b[] = {closure_scale, closure_scale};
    x2[0] = x2[1] = 0.0;
    opts = (sparse_iter_opts_t){.max_iter = 3, .tol = 0x1.008p-47};
    ASSERT_ERR(minres_day4_solve(use_handle, A, equal_b, x2, &opts, NULL, NULL, &result, handle),
               SPARSE_OK);
    double true_res = minres_day4_diagonal_residual(2, near_identity, equal_b, x2);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_TRUE(result.converged);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(isfinite(true_res) && true_res <= opts.tol);
    ASSERT_TRUE(minres_day4_close(result.residual_norm, true_res, 0x1p-50, 0.0));

    x2[0] = x2[1] = 0.0;
    minres_day4_corrupt_ctx_t breakdown_corrupt = {.A = A, .insert_status = SPARSE_OK};
    opts = (sparse_iter_opts_t){.max_iter = 3,
                                .tol = 0x1.008p-47,
                                .callback = minres_day4_corrupt_matrix,
                                .callback_ctx = &breakdown_corrupt};
    ASSERT_ERR(minres_day4_solve(use_handle, A, equal_b, x2, &opts, NULL, NULL, &result, handle),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(breakdown_corrupt.calls, 1);
    ASSERT_ERR(breakdown_corrupt.insert_status, SPARSE_OK);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(isnan(result.residual_norm));
    sparse_free(A);

    const double singular[] = {closure_scale, 0.0};
    A = minres_day4_diagonal(2, singular);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double singular_b[] = {closure_scale, closure_scale * 0x1p-50};
    x2[0] = x2[1] = 0.0;
    opts = (sparse_iter_opts_t){.max_iter = 3, .tol = 0x1p-60};
    ASSERT_ERR(minres_day4_solve(use_handle, A, singular_b, x2, &opts, NULL, NULL, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    true_res = minres_day4_diagonal_residual(2, singular, singular_b, x2);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(isfinite(true_res) && true_res > opts.tol);
    ASSERT_TRUE(minres_day4_close(result.residual_norm, true_res, 0x1p-60, 0.0));
    sparse_free(A);

    const double final_numeric_diagonal[] = {1.0, 2.0};
    A = minres_day4_diagonal(2, final_numeric_diagonal);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    x2[0] = x2[1] = 0.0;
    double final_numeric_b[] = {1.0, 1.0};
    minres_day4_corrupt_ctx_t corrupt = {.A = A, .insert_status = SPARSE_OK};
    opts = (sparse_iter_opts_t){.max_iter = 1,
                                .tol = 0.0,
                                .callback = minres_day4_corrupt_matrix,
                                .callback_ctx = &corrupt};
    ASSERT_ERR(
        minres_day4_solve(use_handle, A, final_numeric_b, x2, &opts, NULL, NULL, &result, handle),
        SPARSE_ERR_NUMERIC);
    ASSERT_EQ(corrupt.calls, 1);
    ASSERT_ERR(corrupt.insert_status, SPARSE_OK);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(isnan(result.residual_norm));
    sparse_free(A);
}

static void test_minres_day4_breakdown_and_scale_contract_oracle(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, MINRES_DAY4_MAX_N));
    minres_day4_check_breakdown_and_scale_route(0, NULL);
    minres_day4_check_breakdown_and_scale_route(1, &handle);
    const double diagonal[] = {1.0, 2.0};
    const double finite_b[] = {1.0, 1.0};
    const double nan_b[] = {NAN, 1.0};
    const double nan_x[] = {NAN, 0.0};
    const double finite_x[] = {0.0, 0.0};
    ASSERT_TRUE(isnan(minres_day4_diagonal_residual(2, diagonal, finite_b, nan_x)));
    ASSERT_TRUE(isnan(minres_day4_diagonal_residual(2, diagonal, nan_b, finite_x)));
    sparse_iter_handle_free(&handle);
}

static void test_minres_day4_cancellation_contract(void) {
    const double diagonal[] = {1.0, 2.0};
    SparseMatrix *A = minres_day4_diagonal(2, diagonal);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {1.0, 1.0};
    double x[] = {0.0, 0.0};
    double history[3] = {-1.0, -1.0, -1.0};
    minres_day4_trace_t trace = {.cancel_step = 0};
    sparse_iter_opts_t opts = {
        .max_iter = 3,
        .tol = 0x1p-60,
        .residual_history = history,
        .residual_history_len = 3,
        .callback = minres_day4_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day4_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_CANCELLED);
    ASSERT_EQ(result.iterations, 0);
    ASSERT_EQ(trace.progress_calls, 1);
    ASSERT_EQ(trace.verbose_calls, 0);
    ASSERT_TRUE(minres_day4_diagonal_residual(2, diagonal, b, x) == 1.0);
    ASSERT_TRUE(result.residual_norm == 1.0);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_FALSE(result.converged);

    x[0] = x[1] = 0.0;
    history[0] = history[1] = history[2] = -1.0;
    trace = (minres_day4_trace_t){.cancel_step = 1};
    result = (sparse_iter_result_t){0};
    ASSERT_ERR(sparse_solve_minres(A, b, x, &opts, NULL, NULL, &result), SPARSE_ERR_CANCELLED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(trace.progress_calls, 2);
    ASSERT_EQ(trace.verbose_calls, 1);
    ASSERT_TRUE(isfinite(history[0]) && history[0] >= 0.0);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_TRUE(result.residual_norm == history[0]);
    ASSERT_FALSE(result.converged);
    sparse_free(A);
}

static void test_minres_day4_block_contract(void) {
    const double diagonal[] = {1.0, 2.0};
    SparseMatrix *A = minres_day4_diagonal(2, diagonal);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double B[] = {1.0, 2.0, 1.0, 0.0, 1.0, 1.0};
    double X[] = {1.0, 1.0, 0.0, 0.0, 0.0, 0.0};
    double history[] = {-1.0, -1.0, -1.0, -1.0};
    minres_day4_trace_t trace = {.cancel_step = -1};
    sparse_iter_opts_t opts = {
        .max_iter = 1,
        .tol = 0x1p-50,
        .residual_history = history,
        .residual_history_len = 4,
        .callback = minres_day4_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day4_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_minres_solve_block(A, B, 3, X, &opts, NULL, NULL, &result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_EQ(trace.verbose_calls, 2);
    ASSERT_EQ(trace.progress_calls, 2);
    ASSERT_TRUE(minres_day4_close(result.residual_norm, sqrt(0.1), 1e-13, 1e-12));
    ASSERT_EQ(result.residual_history_count, 2);
    ASSERT_TRUE(history[0] == 0.0);
    ASSERT_TRUE(isfinite(history[1]) && history[1] > 0.0);
    ASSERT_TRUE(history[2] == -1.0 && history[3] == -1.0);

    const double closure_scale = 0x1p-1010;
    const double closure_diagonal[] = {closure_scale, closure_scale * (1.0 + 0x1p-44)};
    SparseMatrix *closure_A = minres_day4_diagonal(2, closure_diagonal);
    ASSERT_NOT_NULL(closure_A);
    if (!closure_A) {
        sparse_free(A);
        return;
    }
    double closure_B[] = {closure_scale, closure_scale * 0.5, closure_scale, closure_scale};
    double closure_X[] = {0.0, 0.0, 0.0, 0.0};
    opts = (sparse_iter_opts_t){.max_iter = 3, .tol = 0x1.999cp-46};
    ASSERT_ERR(
        sparse_minres_solve_block(closure_A, closure_B, 2, closure_X, &opts, NULL, NULL, &result),
        SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(result.breakdown);
    ASSERT_TRUE(result.residual_norm > opts.tol);
    ASSERT_TRUE(minres_day4_diagonal_residual(2, closure_diagonal, closure_B, closure_X) <=
                opts.tol);
    ASSERT_TRUE(minres_day4_diagonal_residual(2, closure_diagonal, closure_B + 2, closure_X + 2) >
                opts.tol);
    sparse_free(closure_A);

    double invalid_B[] = {1.0, 0.0, NAN, 0.0, 2.0, 0.0};
    double invalid_X[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    opts = (sparse_iter_opts_t){.max_iter = 2, .tol = 0x1p-40};
    ASSERT_ERR(sparse_minres_solve_block(A, invalid_B, 3, invalid_X, &opts, NULL, NULL, &result),
               SPARSE_ERR_BADARG);
    for (idx_t i = 0; i < 6; i++)
        ASSERT_TRUE(invalid_X[i] == 0.0);

    double active_B[] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    double active_X[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    minres_day4_precond_ctx_t precond = {.mode = MINRES_DAY4_PRECOND_NUMERIC_MIDDLE};
    ASSERT_ERR(sparse_minres_solve_block(A, active_B, 3, active_X, &opts,
                                         minres_day4_preconditioner, &precond, &result),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(precond.calls, 3);
    ASSERT_TRUE(active_X[4] == 0.0 && active_X[5] == 0.0);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_FALSE(result.converged);

    memset(active_X, 0, sizeof(active_X));
    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_ERROR_MIDDLE};
    ASSERT_ERR(sparse_minres_solve_block(A, active_B, 3, active_X, &opts,
                                         minres_day4_preconditioner, &precond, &result),
               SPARSE_ERR_IO);
    ASSERT_EQ(precond.calls, 3);
    ASSERT_TRUE(active_X[4] == 0.0 && active_X[5] == 0.0);

    memset(active_X, 0, sizeof(active_X));
    precond = (minres_day4_precond_ctx_t){.mode = MINRES_DAY4_PRECOND_NOT_CONVERGED_MIDDLE};
    ASSERT_ERR(sparse_minres_solve_block(A, active_B, 3, active_X, &opts,
                                         minres_day4_preconditioner, &precond, &result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(precond.calls, 3);
    ASSERT_TRUE(active_X[4] == 0.0 && active_X[5] == 0.0);

#if SPARSE_IDX_BITS == 64
    double impossible_B[] = {0.0};
    double impossible_X[] = {0.0};
    idx_t impossible_nrhs = (idx_t)(SIZE_MAX / (2U * sizeof(double)) + 1U);
    ASSERT_ERR(sparse_minres_solve_block(A, impossible_B, impossible_nrhs, impossible_X, &opts,
                                         NULL, NULL, &result),
               SPARSE_ERR_ALLOC);
#endif

    memset(active_X, 0, sizeof(active_X));
    trace = (minres_day4_trace_t){.cancel_step = -1, .cancel_call = 2};
    opts = (sparse_iter_opts_t){.max_iter = 2,
                                .tol = 0x1p-40,
                                .progress_cb = minres_day4_progress,
                                .progress_user = &trace};
    ASSERT_ERR(sparse_minres_solve_block(A, active_B, 3, active_X, &opts, NULL, NULL, &result),
               SPARSE_ERR_CANCELLED);
    ASSERT_EQ(trace.progress_calls, 2);
    ASSERT_TRUE(active_X[4] == 0.0 && active_X[5] == 0.0);
    sparse_free(A);
}

#endif
