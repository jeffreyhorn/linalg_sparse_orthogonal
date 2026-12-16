#ifndef TEST_MINRES_INITIALIZATION_HELPERS_H
#define TEST_MINRES_INITIALIZATION_HELPERS_H

#include <float.h>

typedef enum {
    MINRES_DAY6_PRECOND_ERROR,
    MINRES_DAY6_PRECOND_OVERFLOW,
    MINRES_DAY6_PRECOND_ZERO,
    MINRES_DAY6_PRECOND_UNDERFLOW,
    MINRES_DAY6_PRECOND_NEGATIVE,
    MINRES_DAY6_PRECOND_NAN,
    MINRES_DAY6_PRECOND_INFINITY,
} minres_day6_precond_mode_t;

typedef struct {
    minres_day6_precond_mode_t mode;
    idx_t preconditioner_calls;
    idx_t verbose_calls;
    idx_t progress_calls;
} minres_day6_trace_t;

static sparse_err_t minres_day6_preconditioner(const void *ctx, idx_t n, const double *r,
                                               double *z) {
    minres_day6_trace_t *trace = (minres_day6_trace_t *)ctx;
    trace->preconditioner_calls++;
    if (trace->mode == MINRES_DAY6_PRECOND_ERROR)
        return SPARSE_ERR_IO;

    for (idx_t i = 0; i < n; i++) {
        switch (trace->mode) {
        case MINRES_DAY6_PRECOND_OVERFLOW:
            z[i] = 0x1p1000 * r[i];
            break;
        case MINRES_DAY6_PRECOND_ZERO:
            z[i] = 0.0;
            break;
        case MINRES_DAY6_PRECOND_UNDERFLOW:
            z[i] = 0x1p-100 * r[i];
            break;
        case MINRES_DAY6_PRECOND_NEGATIVE:
            z[i] = -r[i];
            break;
        case MINRES_DAY6_PRECOND_NAN:
            z[i] = NAN;
            break;
        case MINRES_DAY6_PRECOND_INFINITY:
            z[i] = INFINITY;
            break;
        case MINRES_DAY6_PRECOND_ERROR:
            z[i] = r[i];
            break;
        }
    }
    return SPARSE_OK;
}

static void minres_day6_verbose(const sparse_iter_progress_t *progress, void *ctx) {
    minres_day6_trace_t *trace = (minres_day6_trace_t *)ctx;
    (void)progress;
    trace->verbose_calls++;
}

static int minres_day6_progress(const sparse_progress_t *progress, void *ctx) {
    minres_day6_trace_t *trace = (minres_day6_trace_t *)ctx;
    (void)progress;
    trace->progress_calls++;
    return 0;
}

static SparseMatrix *minres_day6_diagonal(idx_t n, const double *diagonal) {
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

static sparse_err_t minres_day6_solve(int use_handle, const SparseMatrix *A, const double *b,
                                      double *x, const sparse_iter_opts_t *opts,
                                      minres_day6_trace_t *trace, sparse_iter_result_t *result,
                                      sparse_iter_handle_t *handle) {
    if (use_handle)
        return sparse_solve_minres_with_handle(A, b, x, opts, minres_day6_preconditioner, trace,
                                               result, handle);
    return sparse_solve_minres(A, b, x, opts, minres_day6_preconditioner, trace, result);
}

static void minres_day6_assert_no_observability(const minres_day6_trace_t *trace,
                                                const double *history, idx_t history_len) {
    ASSERT_EQ(trace->preconditioner_calls, 0);
    ASSERT_EQ(trace->verbose_calls, 0);
    ASSERT_EQ(trace->progress_calls, 0);
    for (idx_t i = 0; i < history_len; i++)
        ASSERT_TRUE(history[i] == -1.0);
}

static void minres_day6_assert_initial_result(const sparse_iter_result_t *result, double residual,
                                              int converged) {
    ASSERT_EQ(result->iterations, 0);
    ASSERT_TRUE(result->residual_norm == residual);
    ASSERT_EQ(result->converged, converged);
    ASSERT_FALSE(result->stagnated);
    ASSERT_FALSE(result->breakdown);
    ASSERT_EQ(result->residual_history_count, 0);
}

static void minres_day6_check_validation_route(int use_handle, sparse_iter_handle_t *handle) {
    const double identity[] = {1.0, 1.0};
    SparseMatrix *A = minres_day6_diagonal(2, identity);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const double b[] = {1.0, 2.0};
    const double invalid_tolerances[] = {NAN, INFINITY, -INFINITY};
    for (size_t i = 0; i < sizeof(invalid_tolerances) / sizeof(invalid_tolerances[0]); i++) {
        double x[] = {3.0, 4.0};
        double history[] = {-1.0, -1.0};
        minres_day6_trace_t trace = {.mode = MINRES_DAY6_PRECOND_ERROR};
        sparse_iter_opts_t opts = {
            .max_iter = 2,
            .tol = invalid_tolerances[i],
            .residual_history = history,
            .residual_history_len = 2,
            .callback = minres_day6_verbose,
            .callback_ctx = &trace,
            .progress_cb = minres_day6_progress,
            .progress_user = &trace,
        };
        sparse_iter_result_t result = {0};
        ASSERT_ERR(minres_day6_solve(use_handle, A, b, x, &opts, &trace, &result, handle),
                   SPARSE_ERR_BADARG);
        ASSERT_TRUE(x[0] == 3.0 && x[1] == 4.0);
        minres_day6_assert_no_observability(&trace, history, 2);
    }

    double zero_b[] = {0.0, 0.0};
    double invalid_x[] = {NAN, 7.0};
    double history[] = {-1.0};
    minres_day6_trace_t trace = {.mode = MINRES_DAY6_PRECOND_ERROR};
    sparse_iter_opts_t opts = {
        .max_iter = 2,
        .tol = 0x1p-40,
        .residual_history = history,
        .residual_history_len = 1,
        .callback = minres_day6_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day6_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(minres_day6_solve(use_handle, A, zero_b, invalid_x, &opts, &trace, &result, handle),
               SPARSE_ERR_BADARG);
    ASSERT_TRUE(isnan(invalid_x[0]) && invalid_x[1] == 7.0);
    minres_day6_assert_no_observability(&trace, history, 1);

    double invalid_b[] = {INFINITY, 0.0};
    double x[] = {5.0, 6.0};
    trace = (minres_day6_trace_t){.mode = MINRES_DAY6_PRECOND_ERROR};
    ASSERT_ERR(minres_day6_solve(use_handle, A, invalid_b, x, &opts, &trace, &result, handle),
               SPARSE_ERR_BADARG);
    ASSERT_TRUE(x[0] == 5.0 && x[1] == 6.0);
    minres_day6_assert_no_observability(&trace, history, 1);

    sparse_free(A);
}

static void test_minres_day6_validation_precedence(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 2));
    minres_day6_check_validation_route(0, NULL);
    minres_day6_check_validation_route(1, &handle);

    SparseMatrix *nonsquare = sparse_create(1, 2);
    ASSERT_NOT_NULL(nonsquare);
    if (nonsquare) {
        double b[] = {1.0};
        double x[] = {2.0};
        sparse_iter_opts_t invalid_opts = {.max_iter = 2, .tol = NAN};
        sparse_iter_result_t result = {0};
        ASSERT_ERR(sparse_solve_minres(nonsquare, b, x, &invalid_opts, NULL, NULL, &result),
                   SPARSE_ERR_SHAPE);
        ASSERT_TRUE(x[0] == 2.0);
        sparse_free(nonsquare);
    }

    const double diagonal[] = {1.0};
    SparseMatrix *A = minres_day6_diagonal(1, diagonal);
    ASSERT_NOT_NULL(A);
    if (A) {
        double empty_b[] = {0.0};
        double empty_x[] = {0.0};
        sparse_iter_opts_t invalid_opts = {.max_iter = 2, .tol = INFINITY};
        sparse_iter_result_t result = {0};
        ASSERT_ERR(
            sparse_minres_solve_block(A, empty_b, 0, empty_x, &invalid_opts, NULL, NULL, &result),
            SPARSE_ERR_BADARG);
        sparse_free(A);
    }
    sparse_iter_handle_free(&handle);
}

static void minres_day6_check_initial_terminals_route(int use_handle,
                                                      sparse_iter_handle_t *handle) {
    double history[] = {-1.0, -1.0};
    minres_day6_trace_t trace = {.mode = MINRES_DAY6_PRECOND_ERROR};
    sparse_iter_opts_t opts = {
        .max_iter = 3,
        .tol = 0x1p-30,
        .residual_history = history,
        .residual_history_len = 2,
        .callback = minres_day6_verbose,
        .callback_ctx = &trace,
        .progress_cb = minres_day6_progress,
        .progress_user = &trace,
    };
    sparse_iter_result_t result = {0};

    const double extreme_diagonal[] = {DBL_MAX, DBL_MAX};
    SparseMatrix *A = minres_day6_diagonal(2, extreme_diagonal);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double zero_b[] = {0.0, 0.0};
    double x2[] = {DBL_MAX, -DBL_MAX};
    ASSERT_ERR(minres_day6_solve(use_handle, A, zero_b, x2, &opts, &trace, &result, handle),
               SPARSE_OK);
    ASSERT_TRUE(x2[0] == 0.0 && x2[1] == 0.0);
    minres_day6_assert_initial_result(&result, 0.0, 1);
    minres_day6_assert_no_observability(&trace, history, 2);
    sparse_free(A);

    const double diagonal[] = {1.0, 2.0};
    A = minres_day6_diagonal(2, diagonal);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double exact_b[] = {3.0, -4.0};
    x2[0] = 3.0;
    x2[1] = -2.0;
    trace = (minres_day6_trace_t){.mode = MINRES_DAY6_PRECOND_ERROR};
    ASSERT_ERR(minres_day6_solve(use_handle, A, exact_b, x2, &opts, &trace, &result, handle),
               SPARSE_OK);
    ASSERT_TRUE(x2[0] == 3.0 && x2[1] == -2.0);
    minres_day6_assert_initial_result(&result, 0.0, 1);
    minres_day6_assert_no_observability(&trace, history, 2);
    sparse_free(A);

    const double identity[] = {1.0};
    A = minres_day6_diagonal(1, identity);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double near_b[] = {0x1p100};
    double x1[] = {0x1p100 - 0x1p60};
    trace = (minres_day6_trace_t){.mode = MINRES_DAY6_PRECOND_OVERFLOW};
    ASSERT_ERR(minres_day6_solve(use_handle, A, near_b, x1, &opts, &trace, &result, handle),
               SPARSE_OK);
    ASSERT_TRUE(x1[0] == 0x1p100 - 0x1p60);
    minres_day6_assert_initial_result(&result, 0x1p-40, 1);
    minres_day6_assert_no_observability(&trace, history, 2);

    opts.max_iter = 0;
    opts.tol = 0x1p-50;
    double budget_b[] = {0x1p600};
    x1[0] = 0.0;
    trace = (minres_day6_trace_t){.mode = MINRES_DAY6_PRECOND_OVERFLOW};
    ASSERT_ERR(minres_day6_solve(use_handle, A, budget_b, x1, &opts, &trace, &result, handle),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_TRUE(x1[0] == 0.0);
    minres_day6_assert_initial_result(&result, 1.0, 0);
    minres_day6_assert_no_observability(&trace, history, 2);
    sparse_free(A);
}

static void test_minres_day6_initial_terminals_skip_recurrence(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 2));
    minres_day6_check_initial_terminals_route(0, NULL);
    minres_day6_check_initial_terminals_route(1, &handle);
    sparse_iter_handle_free(&handle);
}

static void minres_day6_check_initial_classification_route(int use_handle,
                                                           sparse_iter_handle_t *handle) {
    const double identity[] = {1.0};
    SparseMatrix *A = minres_day6_diagonal(1, identity);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    struct {
        minres_day6_precond_mode_t mode;
        double b;
        sparse_err_t status;
        int breakdown;
        int numeric;
    } cases[] = {
        {MINRES_DAY6_PRECOND_NEGATIVE, 1.0, SPARSE_ERR_BADARG, 0, 0},
        {MINRES_DAY6_PRECOND_ZERO, 1.0, SPARSE_ERR_NOT_CONVERGED, 1, 0},
        {MINRES_DAY6_PRECOND_UNDERFLOW, 0x1p-500, SPARSE_ERR_NOT_CONVERGED, 1, 0},
        {MINRES_DAY6_PRECOND_NAN, 1.0, SPARSE_ERR_NUMERIC, 0, 1},
        {MINRES_DAY6_PRECOND_INFINITY, 1.0, SPARSE_ERR_NUMERIC, 0, 1},
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        double b[] = {cases[i].b};
        double x[] = {0.0};
        double history[] = {-1.0};
        minres_day6_trace_t trace = {.mode = cases[i].mode};
        sparse_iter_opts_t opts = {
            .max_iter = 2,
            .tol = 0x1p-40,
            .residual_history = history,
            .residual_history_len = 1,
            .callback = minres_day6_verbose,
            .callback_ctx = &trace,
            .progress_cb = minres_day6_progress,
            .progress_user = &trace,
        };
        sparse_iter_result_t result = {0};
        ASSERT_ERR(minres_day6_solve(use_handle, A, b, x, &opts, &trace, &result, handle),
                   cases[i].status);
        ASSERT_TRUE(x[0] == 0.0);
        ASSERT_EQ(trace.preconditioner_calls, 1);
        ASSERT_EQ(trace.verbose_calls, 0);
        ASSERT_EQ(trace.progress_calls, 0);
        ASSERT_TRUE(history[0] == -1.0);
        if (cases[i].status != SPARSE_ERR_BADARG) {
            ASSERT_EQ(result.iterations, 0);
            ASSERT_FALSE(result.converged);
            ASSERT_EQ(result.breakdown, cases[i].breakdown);
            ASSERT_EQ(result.residual_history_count, 0);
            if (cases[i].numeric)
                ASSERT_TRUE(isnan(result.residual_norm));
            else
                ASSERT_TRUE(result.residual_norm == 1.0);
        }
    }
    sparse_free(A);
}

static void test_minres_day6_initial_preconditioner_classification(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, 1));
    minres_day6_check_initial_classification_route(0, NULL);
    minres_day6_check_initial_classification_route(1, &handle);
    sparse_iter_handle_free(&handle);
}

#endif
