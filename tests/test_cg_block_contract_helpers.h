#ifndef TEST_CG_BLOCK_CONTRACT_HELPERS_H
#define TEST_CG_BLOCK_CONTRACT_HELPERS_H

#include "sparse_alloc_internal.h"

typedef struct {
    idx_t calls;
    idx_t iterations[8];
    double residuals[8];
    int phase_matches;
    idx_t cancel_on_call;
} cg_day4_block_trace_t;

typedef struct {
    sparse_err_t status;
    sparse_iter_result_t result;
    idx_t callback_calls;
    idx_t progress_calls;
} cg_day5_block_observation_t;

static int cg_day5_block_partial_breakdown_matches(const cg_day5_block_observation_t *observed) {
    return observed->status == SPARSE_ERR_NOT_CONVERGED && observed->result.iterations == 1 &&
           observed->result.converged == 0 && observed->result.stagnated == 0 &&
           observed->result.breakdown == 1 && observed->result.residual_history_count == 1 &&
           observed->result.residual_norm == 1.0 && observed->callback_calls == 1 &&
           observed->progress_calls == 1;
}

static sparse_err_t cg_day4_block_identity_preconditioner(const void *ctx, idx_t n, const double *r,
                                                          double *z) {
    cg_day4_block_trace_t *trace = (cg_day4_block_trace_t *)ctx;
    trace->calls++;
    for (idx_t i = 0; i < n; i++)
        z[i] = r[i];
    return SPARSE_OK;
}

static sparse_err_t cg_day4_block_underflow_residual_preconditioner(const void *ctx, idx_t n,
                                                                    const double *r, double *z) {
    (void)ctx;
    for (idx_t i = 0; i < n; i++)
        z[i] = (i == 0 ? 0x1p-200 : 0x1p-300) * r[i];
    return SPARSE_OK;
}

static void cg_day4_block_verbose_callback(const sparse_iter_progress_t *progress, void *ctx) {
    cg_day4_block_trace_t *trace = (cg_day4_block_trace_t *)ctx;
    if (trace->calls < 8) {
        trace->iterations[trace->calls] = progress->iteration;
        trace->residuals[trace->calls] = progress->residual_norm;
    }
    trace->calls++;
}

static int cg_day4_block_progress_callback(const sparse_progress_t *progress, void *ctx) {
    cg_day4_block_trace_t *trace = (cg_day4_block_trace_t *)ctx;
    if (trace->calls < 8)
        trace->iterations[trace->calls] = progress->step;
    if (strcmp(progress->phase, "cg") != 0)
        trace->phase_matches = 0;
    trace->calls++;
    return trace->cancel_on_call > 0 && trace->calls == trace->cancel_on_call;
}

typedef enum {
    CG_DAY4_BLOCK_PRECOND_ZERO,
    CG_DAY4_BLOCK_PRECOND_NEGATIVE,
    CG_DAY4_BLOCK_PRECOND_NONFINITE,
    CG_DAY4_BLOCK_PRECOND_ZERO_THEN_NONFINITE,
    CG_DAY8_BLOCK_PRECOND_ZERO_THEN_POSITIVE,
    CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_ZERO,
    CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NEGATIVE,
    CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NONFINITE,
} cg_day4_block_preconditioner_mode_t;

typedef struct {
    cg_day4_block_preconditioner_mode_t mode;
    idx_t calls;
} cg_day4_block_preconditioner_t;

static sparse_err_t cg_day4_block_classifying_preconditioner(const void *ctx, idx_t n,
                                                             const double *r, double *z) {
    cg_day4_block_preconditioner_t *state = (cg_day4_block_preconditioner_t *)ctx;
    state->calls++;
    for (idx_t i = 0; i < n; i++) {
        if (state->mode == CG_DAY4_BLOCK_PRECOND_ZERO ||
            (state->mode == CG_DAY4_BLOCK_PRECOND_ZERO_THEN_NONFINITE && state->calls == 1) ||
            (state->mode == CG_DAY8_BLOCK_PRECOND_ZERO_THEN_POSITIVE && state->calls == 1) ||
            (state->mode == CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_ZERO && state->calls > 1))
            z[i] = 0.0;
        else if (state->mode == CG_DAY4_BLOCK_PRECOND_NEGATIVE ||
                 (state->mode == CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NEGATIVE && state->calls > 1))
            z[i] = -r[i];
        else if (state->mode == CG_DAY4_BLOCK_PRECOND_NONFINITE ||
                 state->mode == CG_DAY4_BLOCK_PRECOND_ZERO_THEN_NONFINITE ||
                 (state->mode == CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NONFINITE && state->calls > 1))
            z[i] = NAN;
        else
            z[i] = r[i];
    }
    return SPARSE_OK;
}

static SparseMatrix *cg_day4_block_diagonal(double first, double second) {
    SparseMatrix *A = sparse_create(2, 2);
    if (!A)
        return NULL;
    if ((first != 0.0 && sparse_insert(A, 0, 0, first) != SPARSE_OK) ||
        (second != 0.0 && sparse_insert(A, 1, 1, second) != SPARSE_OK)) {
        sparse_free(A);
        return NULL;
    }
    return A;
}

static void test_cg_day4_block_mixed_initial_and_budget(void) {
    SparseMatrix *identity = sparse_create(1, 1);
    ASSERT_NOT_NULL(identity);
    if (!identity)
        return;
    ASSERT_ERR(sparse_insert(identity, 0, 0, 1.0), SPARSE_OK);
    double B[] = {0x1p100, 0x1p-100};
    double X[] = {0x1p100 - 0x1p60, 0.0};
    cg_day4_block_trace_t preconditioner_trace = {0};
    sparse_iter_opts_t opts = {.max_iter = 3, .tol = 0x1p-30};
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(identity, B, 2, X, &opts,
                                     cg_day4_block_identity_preconditioner, &preconditioner_trace,
                                     &result),
               SPARSE_OK);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(preconditioner_trace.calls, 1);
    ASSERT_TRUE(isfinite(result.residual_norm));
    ASSERT_TRUE(result.residual_norm <= opts.tol);
    ASSERT_NEAR(X[0], B[0] - 0x1p60, 0.0);
    ASSERT_NEAR(X[1], B[1], 0.0);
    sparse_free(identity);

    SparseMatrix *diagonal = cg_day4_block_diagonal(1.0, 2.0);
    ASSERT_NOT_NULL(diagonal);
    if (!diagonal)
        return;
    double budget_B[] = {1.0, 2.0, 1.0, 1.0};
    double budget_X[] = {1.0, 1.0, 0.0, 0.0};
    sparse_iter_opts_t budget_opts = {.max_iter = 0, .tol = 0x1p-40};
    sparse_iter_result_t budget_result = {0};
    preconditioner_trace.calls = 0;
    ASSERT_ERR(sparse_cg_solve_block(diagonal, budget_B, 2, budget_X, &budget_opts,
                                     cg_day4_block_identity_preconditioner, &preconditioner_trace,
                                     &budget_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(budget_result.iterations, 0);
    ASSERT_EQ(preconditioner_trace.calls, 0);
    ASSERT_NEAR(budget_result.residual_norm, 1.0, 0.0);
    ASSERT_NEAR(budget_X[0], 1.0, 0.0);
    ASSERT_NEAR(budget_X[1], 1.0, 0.0);
    sparse_free(diagonal);
}

static void test_cg_day4_block_partial_breakdown_preserves_good_column(void) {
    SparseMatrix *A = cg_day4_block_diagonal(0.0, 1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double B[] = {1.0, 0.0, 0.0, 1.0};
    double X[] = {0.0, 0.0, 0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 3, .tol = 0x1p-40};
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_FALSE(result.converged);
    ASSERT_TRUE(isfinite(result.residual_norm));
    ASSERT_NEAR(result.residual_norm, 1.0, 0.0);
    ASSERT_NEAR(X[0], 0.0, 0.0);
    ASSERT_NEAR(X[1], 0.0, 0.0);
    ASSERT_NEAR(X[2], 0.0, 0.0);
    ASSERT_NEAR(X[3], 1.0, 0.0);
    sparse_free(A);
}

static void test_cg_day4_block_frozen_contract_discrepancy_probe(void) {
    SparseMatrix *A = cg_day4_block_diagonal(0.0, 1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double B[] = {1.0, 0.0, 0.0, 1.0};
    double X[] = {0.0, 0.0, 0.0, 0.0};
    double history[2] = {0.0, 0.0};
    cg_day4_block_trace_t verbose_trace = {0}, progress_trace = {0};
    sparse_iter_opts_t opts = {
        .max_iter = 3,
        .tol = 0x1p-40,
        .residual_history = history,
        .residual_history_len = 2,
        .callback = cg_day4_block_verbose_callback,
        .callback_ctx = &verbose_trace,
        .progress_cb = cg_day4_block_progress_callback,
        .progress_user = &progress_trace,
    };
    sparse_iter_result_t result = {0};
    sparse_err_t status = sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result);
    idx_t discrepancies = 0;
    if (status != SPARSE_ERR_NOT_CONVERGED)
        discrepancies++;
    if (result.iterations != 1)
        discrepancies++;
    if (!result.breakdown)
        discrepancies++;
    if (result.residual_history_count != 1)
        discrepancies++;
    if (verbose_trace.calls != 1)
        discrepancies++;
    if (progress_trace.calls != 1)
        discrepancies++;

    ASSERT_EQ(discrepancies, 0);
    ASSERT_ERR(status, SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_TRUE(result.breakdown);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_EQ(verbose_trace.calls, 1);
    ASSERT_EQ(progress_trace.calls, 1);
    sparse_free(A);
}

static void test_cg_day4_block_preconditioner_classification_probe(void) {
    SparseMatrix *A = sparse_create(1, 1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    ASSERT_ERR(sparse_insert(A, 0, 0, 1.0), SPARSE_OK);
    double B[] = {1.0, 2.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 0x1p-40};

    double zero_X[] = {0.0, 0.0};
    cg_day4_block_preconditioner_t zero = {.mode = CG_DAY4_BLOCK_PRECOND_ZERO};
    sparse_iter_result_t zero_result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, zero_X, &opts,
                                     cg_day4_block_classifying_preconditioner, &zero, &zero_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(zero.calls, 2);
    ASSERT_TRUE(zero_result.breakdown);
    ASSERT_NEAR(zero_result.residual_norm, 1.0, 0.0);

    double negative_X[] = {0.0, 0.0};
    cg_day4_block_preconditioner_t negative = {.mode = CG_DAY4_BLOCK_PRECOND_NEGATIVE};
    sparse_iter_result_t negative_result = {0};
    sparse_err_t negative_status =
        sparse_cg_solve_block(A, B, 2, negative_X, &opts, cg_day4_block_classifying_preconditioner,
                              &negative, &negative_result);
    ASSERT_EQ(negative.calls, 1);
    ASSERT_ERR(negative_status, SPARSE_ERR_BADARG);

    double nonfinite_X[] = {0.0, 0.0};
    cg_day4_block_preconditioner_t nonfinite = {.mode = CG_DAY4_BLOCK_PRECOND_NONFINITE};
    sparse_iter_result_t nonfinite_result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, nonfinite_X, &opts,
                                     cg_day4_block_classifying_preconditioner, &nonfinite,
                                     &nonfinite_result),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(nonfinite.calls, 1);
    ASSERT_TRUE(isnan(nonfinite_result.residual_norm));

    double mixed_X[] = {0.0, 0.0};
    cg_day4_block_preconditioner_t mixed = {
        .mode = CG_DAY4_BLOCK_PRECOND_ZERO_THEN_NONFINITE,
    };
    sparse_iter_result_t mixed_result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, mixed_X, &opts,
                                     cg_day4_block_classifying_preconditioner, &mixed,
                                     &mixed_result),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(mixed.calls, 2);
    ASSERT_TRUE(mixed_result.breakdown);
    ASSERT_FALSE(mixed_result.stagnated);
    ASSERT_EQ(mixed_result.iterations, 0);
    ASSERT_EQ(mixed_result.residual_history_count, 0);
    ASSERT_TRUE(isnan(mixed_result.residual_norm));
    sparse_free(A);
}

static void test_cg_day4_block_partial_numeric_failure_preserves_productive_step(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 0x1p600);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {1.0, 0.0, 0.0, 0x1p300};
    double X[] = {0.0, 0.0, 0.0, 0.0};
    double history[] = {-1.0};
    sparse_iter_opts_t opts = {
        .max_iter = 2,
        .tol = 0x1p-40,
        .residual_history = history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result), SPARSE_ERR_NUMERIC);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_NEAR(X[0], 1.0, 0.0);
    ASSERT_NEAR(X[1], 0.0, 0.0);
    ASSERT_NEAR(X[2], 0.0, 0.0);
    ASSERT_NEAR(X[3], 0.0, 0.0);
    ASSERT_NEAR(history[0], -1.0, 0.0);
    sparse_free(A);
}

static void test_cg_day4_block_metric_failure_retains_completed_step(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {0x1p600, 0x1p-600};
    double X[] = {0.0, 0.0};
    double history[] = {-1.0};
    sparse_iter_opts_t opts = {
        .max_iter = 2,
        .tol = 0.0,
        .residual_history = history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 1, X, &opts,
                                     cg_day4_block_underflow_residual_preconditioner, NULL,
                                     &result),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 0);
    ASSERT_TRUE(isnan(result.residual_norm));
    ASSERT_NEAR(history[0], -1.0, 0.0);
    ASSERT_NEAR(X[0], 0x1p600, 0.0);
    ASSERT_TRUE(X[1] > 0.0 && isfinite(X[1]));
    sparse_free(A);
}

static void test_cg_day5_block_aggregation_oracle_rejects_mutations(void) {
    cg_day5_block_observation_t observed = {
        .status = SPARSE_ERR_NOT_CONVERGED,
        .result = {.iterations = 1,
                   .residual_norm = 1.0,
                   .converged = 0,
                   .stagnated = 0,
                   .breakdown = 1,
                   .residual_history_count = 1},
        .callback_calls = 1,
        .progress_calls = 1,
    };
    ASSERT_TRUE(cg_day5_block_partial_breakdown_matches(&observed));

    observed.result.iterations = 3;
    ASSERT_FALSE(cg_day5_block_partial_breakdown_matches(&observed));
    observed.result.iterations = 1;
    observed.result.breakdown = 0;
    ASSERT_FALSE(cg_day5_block_partial_breakdown_matches(&observed));
    observed.result.breakdown = 1;
    observed.result.residual_norm = 0.0;
    ASSERT_FALSE(cg_day5_block_partial_breakdown_matches(&observed));
    observed.result.residual_norm = 1.0;
    observed.callback_calls = 0;
    ASSERT_FALSE(cg_day5_block_partial_breakdown_matches(&observed));
}

static void test_cg_day8_block_observability_and_stagnation(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {1.0, 0.0, 1.0, 1.0};

    double X[] = {0.0, 0.0, 0.0, 0.0};
    double history[] = {-1.0};
    cg_day4_block_trace_t preconditioner = {0};
    cg_day4_block_trace_t verbose = {0};
    cg_day4_block_trace_t progress = {.phase_matches = 1};
    sparse_iter_opts_t opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .callback = cg_day4_block_verbose_callback,
        .callback_ctx = &verbose,
        .progress_cb = cg_day4_block_progress_callback,
        .progress_user = &progress,
        .residual_history = history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, cg_day4_block_identity_preconditioner,
                                     &preconditioner, &result),
               SPARSE_OK);
    ASSERT_EQ(result.iterations, 2);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_NEAR(history[0], 1.0 / 3.0, 1e-15);
    ASSERT_EQ(verbose.calls, 2);
    ASSERT_EQ(verbose.iterations[0], 0);
    ASSERT_EQ(verbose.iterations[1], 1);
    ASSERT_NEAR(verbose.residuals[0], 1.0, 0.0);
    ASSERT_NEAR(verbose.residuals[1], 1.0 / 3.0, 1e-15);
    ASSERT_EQ(progress.calls, 2);
    ASSERT_EQ(progress.iterations[0], 0);
    ASSERT_EQ(progress.iterations[1], 1);
    ASSERT_TRUE(progress.phase_matches);
    ASSERT_EQ(preconditioner.calls, 3);

    double stagnation_X[] = {0.0, 0.0, 0.0, 0.0};
    double stagnation_history[] = {-1.0, -1.0};
    cg_day4_block_trace_t stagnation_preconditioner = {0};
    cg_day4_block_trace_t stagnation_verbose = {0};
    cg_day4_block_trace_t stagnation_progress = {.phase_matches = 1};
    sparse_iter_opts_t stagnation_opts = opts;
    stagnation_opts.stagnation_window = 1;
    stagnation_opts.callback_ctx = &stagnation_verbose;
    stagnation_opts.progress_user = &stagnation_progress;
    stagnation_opts.residual_history = stagnation_history;
    stagnation_opts.residual_history_len = 2;
    sparse_iter_result_t stagnation_result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, stagnation_X, &stagnation_opts,
                                     cg_day4_block_identity_preconditioner,
                                     &stagnation_preconditioner, &stagnation_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(stagnation_result.iterations, 1);
    ASSERT_TRUE(stagnation_result.stagnated);
    ASSERT_FALSE(stagnation_result.breakdown);
    ASSERT_EQ(stagnation_result.residual_history_count, 1);
    ASSERT_NEAR(stagnation_result.residual_norm, 1.0 / 3.0, 1e-15);
    ASSERT_EQ(stagnation_preconditioner.calls, 2);
    ASSERT_EQ(stagnation_verbose.calls, 1);
    ASSERT_EQ(stagnation_progress.calls, 1);
    sparse_free(A);
}

static void test_cg_day8_block_cancellation_retains_completed_state(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {1.0, 0.0, 1.0, 1.0};
    for (idx_t cancel_on_call = 1; cancel_on_call <= 2; cancel_on_call++) {
        double X[] = {0.0, 0.0, 0.0, 0.0};
        double history[] = {-1.0, -1.0};
        cg_day4_block_trace_t preconditioner = {0};
        cg_day4_block_trace_t verbose = {0};
        cg_day4_block_trace_t progress = {
            .phase_matches = 1,
            .cancel_on_call = cancel_on_call,
        };
        sparse_iter_opts_t opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .callback = cg_day4_block_verbose_callback,
            .callback_ctx = &verbose,
            .progress_cb = cg_day4_block_progress_callback,
            .progress_user = &progress,
            .residual_history = history,
            .residual_history_len = 2,
        };
        sparse_iter_result_t result = {0};
        ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, cg_day4_block_identity_preconditioner,
                                         &preconditioner, &result),
                   SPARSE_ERR_CANCELLED);
        ASSERT_EQ(result.iterations, cancel_on_call - 1);
        ASSERT_EQ(result.residual_history_count, cancel_on_call - 1);
        ASSERT_EQ(progress.calls, cancel_on_call);
        ASSERT_EQ(verbose.calls, cancel_on_call - 1);
        ASSERT_TRUE(progress.phase_matches);
        if (cancel_on_call == 1) {
            ASSERT_NEAR(X[0], 0.0, 0.0);
            ASSERT_NEAR(X[2], 0.0, 0.0);
            ASSERT_EQ(preconditioner.calls, 2);
        } else {
            ASSERT_NEAR(X[0], 1.0, 0.0);
            ASSERT_NEAR(X[2], 2.0 / 3.0, 1e-15);
            ASSERT_EQ(preconditioner.calls, 3);
        }
    }

    double X[] = {0.0, 0.0, 0.0, 0.0};
    double history[] = {-1.0, -1.0};
    cg_day4_block_preconditioner_t preconditioner = {
        .mode = CG_DAY8_BLOCK_PRECOND_ZERO_THEN_POSITIVE,
    };
    cg_day4_block_trace_t progress = {
        .phase_matches = 1,
        .cancel_on_call = 2,
    };
    sparse_iter_opts_t opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .progress_cb = cg_day4_block_progress_callback,
        .progress_user = &progress,
        .residual_history = history,
        .residual_history_len = 2,
    };
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, cg_day4_block_classifying_preconditioner,
                                     &preconditioner, &result),
               SPARSE_ERR_CANCELLED);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.residual_history_count, 1);
    ASSERT_TRUE(result.breakdown);
    ASSERT_NEAR(result.residual_norm, 1.0, 0.0);
    ASSERT_NEAR(history[0], 1.0, 0.0);
    ASSERT_NEAR(X[0], 0.0, 0.0);
    ASSERT_NEAR(X[2], 2.0 / 3.0, 1e-15);
    ASSERT_EQ(preconditioner.calls, 3);
    ASSERT_EQ(progress.calls, 2);
    ASSERT_TRUE(progress.phase_matches);
    sparse_free(A);
}

static void test_cg_day8_block_late_recurrence_classification(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {1.0, 1.0};
    const cg_day4_block_preconditioner_mode_t modes[] = {
        CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_ZERO,
        CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NEGATIVE,
        CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NONFINITE,
    };
    const sparse_err_t statuses[] = {
        SPARSE_ERR_NOT_CONVERGED,
        SPARSE_ERR_BADARG,
        SPARSE_ERR_NUMERIC,
    };
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); i++) {
        double X[] = {0.0, 0.0};
        double history[] = {-1.0, -1.0};
        cg_day4_block_preconditioner_t preconditioner = {.mode = modes[i]};
        sparse_iter_opts_t opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .residual_history = history,
            .residual_history_len = 2,
        };
        sparse_iter_result_t result = {0};
        ASSERT_ERR(sparse_cg_solve_block(A, B, 1, X, &opts,
                                         cg_day4_block_classifying_preconditioner, &preconditioner,
                                         &result),
                   statuses[i]);
        ASSERT_EQ(preconditioner.calls, 2);
        ASSERT_NEAR(X[0], 2.0 / 3.0, 1e-15);
        ASSERT_NEAR(X[1], 2.0 / 3.0, 1e-15);
        if (modes[i] == CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_ZERO) {
            ASSERT_EQ(result.iterations, 1);
            ASSERT_TRUE(result.breakdown);
            ASSERT_EQ(result.residual_history_count, 1);
            ASSERT_NEAR(result.residual_norm, 1.0 / 3.0, 1e-15);
        } else if (modes[i] == CG_DAY8_BLOCK_PRECOND_POSITIVE_THEN_NONFINITE) {
            ASSERT_EQ(result.iterations, 1);
            ASSERT_EQ(result.residual_history_count, 1);
            ASSERT_TRUE(isnan(result.residual_norm));
        }
    }
    sparse_free(A);
}

static void test_cg_day8_block_matches_independent_scalar_columns(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 2.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    const double B[] = {1.0, 0.0, 1.0, 1.0, 0.0, 2.0};
    double block_X[6] = {0.0};
    sparse_iter_opts_t opts = {.max_iter = 4, .tol = 0x1p-50};
    sparse_iter_result_t block_result = {0};
    ASSERT_ERR(sparse_cg_solve_block(A, B, 3, block_X, &opts, NULL, NULL, &block_result),
               SPARSE_OK);

    idx_t max_scalar_iterations = 0;
    double max_scalar_residual = 0.0;
    for (idx_t k = 0; k < 3; k++) {
        double scalar_x[] = {0.0, 0.0};
        sparse_iter_result_t scalar_result = {0};
        ASSERT_ERR(sparse_solve_cg(A, &B[2 * k], scalar_x, &opts, NULL, NULL, &scalar_result),
                   SPARSE_OK);
        if (scalar_result.iterations > max_scalar_iterations)
            max_scalar_iterations = scalar_result.iterations;
        if (scalar_result.residual_norm > max_scalar_residual)
            max_scalar_residual = scalar_result.residual_norm;
        ASSERT_NEAR(block_X[2 * k], scalar_x[0], 1e-15);
        ASSERT_NEAR(block_X[2 * k + 1], scalar_x[1], 1e-15);
    }
    ASSERT_EQ(block_result.iterations, max_scalar_iterations);
    ASSERT_NEAR(block_result.residual_norm, max_scalar_residual, 1e-15);
    ASSERT_TRUE(block_result.converged);
    sparse_free(A);
}

static void test_cg_day8_zero_rhs_count_validation_precedence(void) {
    SparseMatrix *rectangular = sparse_create(1, 2);
    SparseMatrix *identity = sparse_create(1, 1);
    ASSERT_NOT_NULL(rectangular);
    ASSERT_NOT_NULL(identity);
    if (!rectangular || !identity) {
        sparse_free(rectangular);
        sparse_free(identity);
        return;
    }
    REQUIRE_OK(sparse_insert(identity, 0, 0, 1.0));
    double dummy = 0.0;
    sparse_iter_opts_t invalid_opts = {.max_iter = 1, .tol = NAN};
    ASSERT_ERR(sparse_cg_solve_block(rectangular, &dummy, 0, &dummy, NULL, NULL, NULL, NULL),
               SPARSE_ERR_SHAPE);
    ASSERT_ERR(sparse_cg_solve_block(identity, &dummy, 0, &dummy, &invalid_opts, NULL, NULL, NULL),
               SPARSE_ERR_BADARG);
    sparse_free(identity);
    sparse_free(rectangular);
}

static void test_cg_day10_block_allocation_boundaries_retry_cleanly(void) {
    SparseMatrix *A = cg_day4_block_diagonal(1.0, 1.0);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const double B[] = {1.0, 2.0, 3.0, 4.0};
    const long allocation_sites = 3;
    for (long fail_site = 0; fail_site < allocation_sites; fail_site++) {
        for (idx_t repetition = 0; repetition < 4; repetition++) {
            double X_storage[] = {11.0, 0.0, 0.0, 0.0, 0.0, 22.0};
            double *X = &X_storage[1];
            double history[] = {-1.0, -1.0};
            sparse_iter_opts_t opts = {
                .max_iter = 3,
                .tol = 0x1p-40,
                .stagnation_window = 2,
                .residual_history = history,
                .residual_history_len = 2,
            };
            sparse_iter_result_t result = {.iterations = 77,
                                           .residual_norm = 7.0,
                                           .converged = 1,
                                           .stagnated = 1,
                                           .residual_history_count = 77,
                                           .breakdown = 1};
            sparse_alloc_test_fail_after(fail_site);
            ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result),
                       SPARSE_ERR_ALLOC);
            sparse_alloc_test_reset();
            ASSERT_NEAR(X_storage[0], 11.0, 0.0);
            ASSERT_NEAR(X_storage[5], 22.0, 0.0);
            ASSERT_NEAR(history[0], -1.0, 0.0);
            ASSERT_NEAR(history[1], -1.0, 0.0);

            for (idx_t i = 0; i < 4; i++)
                X[i] = 0.0;
            memset(&result, 0, sizeof(result));
            ASSERT_ERR(sparse_cg_solve_block(A, B, 2, X, &opts, NULL, NULL, &result), SPARSE_OK);
            ASSERT_TRUE(result.converged);
            ASSERT_EQ(result.iterations, 1);
            ASSERT_EQ(result.residual_history_count, 1);
            for (idx_t i = 0; i < 4; i++)
                ASSERT_NEAR(X[i], B[i], 0.0);
        }
    }

    double probe_X[] = {0.0, 0.0, 0.0, 0.0};
    double probe_history[] = {-1.0, -1.0};
    sparse_iter_opts_t probe_opts = {
        .max_iter = 3,
        .tol = 0x1p-40,
        .stagnation_window = 2,
        .residual_history = probe_history,
        .residual_history_len = 2,
    };
    sparse_iter_result_t probe_result = {0};
    sparse_alloc_test_fail_after(allocation_sites);
    ASSERT_ERR(sparse_cg_solve_block(A, B, 2, probe_X, &probe_opts, NULL, NULL, &probe_result),
               SPARSE_OK);
    sparse_alloc_test_reset();
    ASSERT_TRUE(probe_result.converged);
    ASSERT_EQ(probe_result.iterations, 1);
    ASSERT_EQ(probe_result.residual_history_count, 1);
    sparse_alloc_test_reset();
    sparse_free(A);
}

#endif
