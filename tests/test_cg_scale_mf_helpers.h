#ifndef TEST_CG_SCALE_MF_HELPERS_H
#define TEST_CG_SCALE_MF_HELPERS_H

typedef struct {
    idx_t n;
    double dense[4];
    idx_t calls;
    idx_t fail_on_call;
    sparse_err_t fail_status;
} cg_day4_operator_t;

typedef enum {
    CG_DAY4_PRECOND_POSITIVE,
    CG_DAY4_PRECOND_ZERO,
    CG_DAY4_PRECOND_NEGATIVE,
    CG_DAY4_PRECOND_NONFINITE,
    CG_DAY4_PRECOND_LARGE,
    CG_DAY4_PRECOND_STATEFUL,
    CG_DAY4_PRECOND_UNDERFLOW_RESIDUAL,
    CG_DAY6_PRECOND_ZERO_AFTER_FIRST,
    CG_DAY6_PRECOND_NONFINITE_AFTER_FIRST,
    CG_DAY7_PRECOND_NEGATIVE_AFTER_FIRST,
    CG_DAY7_PRECOND_ERROR_AFTER_FIRST,
} cg_day4_preconditioner_mode_t;

typedef struct {
    cg_day4_preconditioner_mode_t mode;
    idx_t calls;
} cg_day4_preconditioner_t;

static sparse_err_t cg_day4_matvec(const void *ctx, idx_t n, const double *x, double *y) {
    cg_day4_operator_t *op = (cg_day4_operator_t *)ctx;
    if (n != op->n)
        return SPARSE_ERR_SHAPE;
    op->calls++;
    if (op->fail_on_call > 0 && op->calls == op->fail_on_call)
        return op->fail_status;
    for (idx_t row = 0; row < n; row++) {
        y[row] = 0.0;
        for (idx_t col = 0; col < n; col++)
            y[row] += op->dense[(size_t)row * (size_t)n + (size_t)col] * x[col];
    }
    return SPARSE_OK;
}

static sparse_err_t cg_day4_precondition(const void *ctx, idx_t n, const double *r, double *z) {
    cg_day4_preconditioner_t *state = (cg_day4_preconditioner_t *)ctx;
    state->calls++;
    if (state->mode == CG_DAY7_PRECOND_ERROR_AFTER_FIRST && state->calls > 1)
        return SPARSE_ERR_SHAPE;
    for (idx_t i = 0; i < n; i++) {
        switch (state->mode) {
        case CG_DAY4_PRECOND_POSITIVE:
            z[i] = r[i];
            break;
        case CG_DAY4_PRECOND_ZERO:
            z[i] = 0.0;
            break;
        case CG_DAY4_PRECOND_NEGATIVE:
            z[i] = -r[i];
            break;
        case CG_DAY4_PRECOND_NONFINITE:
            z[i] = NAN;
            break;
        case CG_DAY4_PRECOND_LARGE:
            z[i] = 0x1p500 * r[i];
            break;
        case CG_DAY4_PRECOND_STATEFUL:
            z[i] = (i == 0) ? r[i] : 0x1p1000 * r[i];
            break;
        case CG_DAY4_PRECOND_UNDERFLOW_RESIDUAL:
            z[i] = (i == 0 ? 0x1p-200 : 0x1p-300) * r[i];
            break;
        case CG_DAY6_PRECOND_ZERO_AFTER_FIRST:
            z[i] = state->calls == 1 ? r[i] : 0.0;
            break;
        case CG_DAY6_PRECOND_NONFINITE_AFTER_FIRST:
            z[i] = state->calls == 1 ? r[i] : NAN;
            break;
        case CG_DAY7_PRECOND_NEGATIVE_AFTER_FIRST:
            z[i] = state->calls == 1 ? r[i] : -r[i];
            break;
        case CG_DAY7_PRECOND_ERROR_AFTER_FIRST:
            z[i] = r[i];
            break;
        }
    }
    return SPARSE_OK;
}

static void test_cg_day4_extreme_scale_initial_and_budget_ordering(void) {
    SparseMatrix *A = build_identity(1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    double b[] = {0x1p600};
    double assembled_x[] = {0x1p600 - 0x1p560};
    double mf_x[] = {0x1p600 - 0x1p560};
    sparse_iter_opts_t opts = {.max_iter = 3, .tol = 0x1p-30};
    sparse_iter_result_t assembled_result = {0}, mf_result = {0};
    cg_day4_preconditioner_t assembled_precond = {.mode = CG_DAY4_PRECOND_LARGE};
    cg_day4_preconditioner_t mf_precond = {.mode = CG_DAY4_PRECOND_LARGE};
    cg_day4_operator_t identity = {.n = 1, .dense = {1.0}};

    ASSERT_ERR(sparse_solve_cg(A, b, assembled_x, &opts, cg_day4_precondition, &assembled_precond,
                               &assembled_result),
               SPARSE_OK);
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &identity, 1, b, mf_x, &opts,
                                  cg_day4_precondition, &mf_precond, &mf_result),
               SPARSE_OK);
    ASSERT_EQ(assembled_result.iterations, 0);
    ASSERT_EQ(mf_result.iterations, 0);
    ASSERT_EQ(assembled_precond.calls, 0);
    ASSERT_EQ(mf_precond.calls, 0);
    ASSERT_EQ(identity.calls, 2);
    ASSERT_NEAR(assembled_result.residual_norm, 0x1p-40, 0x1p-51);
    ASSERT_NEAR(mf_result.residual_norm, 0x1p-40, 0x1p-51);

    double zero_budget_b[] = {1.0, 2.0};
    double zero_budget_x[] = {0.0, 0.0};
    cg_day4_operator_t diagonal = {.n = 2, .dense = {1.0, 0.0, 0.0, 2.0}};
    cg_day4_preconditioner_t zero_budget_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
    sparse_iter_opts_t zero_budget_opts = {.max_iter = 0, .tol = 0x1p-40};
    sparse_iter_result_t zero_budget_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &diagonal, 2, zero_budget_b, zero_budget_x,
                                  &zero_budget_opts, cg_day4_precondition, &zero_budget_precond,
                                  &zero_budget_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(zero_budget_result.iterations, 0);
    ASSERT_NEAR(zero_budget_result.residual_norm, 1.0, 0.0);
    ASSERT_EQ(zero_budget_precond.calls, 0);
    ASSERT_EQ(diagonal.calls, 2);
    sparse_free(A);
}

static void test_cg_day4_postupdate_and_subnormal_ordering(void) {
    cg_day4_operator_t structured = {
        .n = 2,
        .dense = {1.0, 0x1p-40, 0x1p-40, 1.0},
    };
    cg_day4_preconditioner_t stateful = {.mode = CG_DAY4_PRECOND_STATEFUL};
    double b[] = {0x1p60, 0.0}, x[] = {0.0, 0.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 1e-10};
    sparse_iter_result_t result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &structured, 2, b, x, &opts, cg_day4_precondition,
                                  &stateful, &result),
               SPARSE_OK);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(stateful.calls, 1);
    ASSERT_EQ(structured.calls, 3);
    ASSERT_TRUE(result.residual_norm <= opts.tol);

    const double subnormal = 0x0.0000000000001p-1022;
    cg_day4_operator_t perturbed_identity = {
        .n = 2,
        .dense = {1.0, subnormal, subnormal, 1.0},
    };
    cg_day4_preconditioner_t positive = {.mode = CG_DAY4_PRECOND_POSITIVE};
    double subnormal_b[] = {1.0, 1.0}, subnormal_x[] = {0.0, 0.0};
    sparse_iter_result_t subnormal_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &perturbed_identity, 2, subnormal_b, subnormal_x,
                                  &opts, cg_day4_precondition, &positive, &subnormal_result),
               SPARSE_OK);
    ASSERT_EQ(subnormal_result.iterations, 1);
    ASSERT_EQ(positive.calls, 1);
    ASSERT_NEAR(subnormal_x[0], 1.0, 0.0);
    ASSERT_NEAR(subnormal_x[1], 1.0, 0.0);
}

static void test_cg_day4_postupdate_metric_failure_retains_completed_step(void) {
    SparseMatrix *A = build_identity(2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const double b[] = {0x1p600, 0x1p-600};
    double assembled_x[] = {0.0, 0.0}, mf_x[] = {0.0, 0.0};
    double assembled_history[] = {-1.0}, mf_history[] = {-1.0};
    sparse_iter_opts_t assembled_opts = {
        .max_iter = 2,
        .tol = 0.0,
        .residual_history = assembled_history,
        .residual_history_len = 1,
    };
    sparse_iter_opts_t mf_opts = assembled_opts;
    mf_opts.residual_history = mf_history;
    cg_day4_preconditioner_t assembled_precond = {
        .mode = CG_DAY4_PRECOND_UNDERFLOW_RESIDUAL,
    };
    cg_day4_preconditioner_t mf_precond = {
        .mode = CG_DAY4_PRECOND_UNDERFLOW_RESIDUAL,
    };
    cg_day4_operator_t identity = {.n = 2, .dense = {1.0, 0.0, 0.0, 1.0}};
    sparse_iter_result_t assembled_result = {0}, mf_result = {0};

    ASSERT_ERR(sparse_solve_cg(A, b, assembled_x, &assembled_opts, cg_day4_precondition,
                               &assembled_precond, &assembled_result),
               SPARSE_ERR_NUMERIC);
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &identity, 2, b, mf_x, &mf_opts,
                                  cg_day4_precondition, &mf_precond, &mf_result),
               SPARSE_ERR_NUMERIC);
    ASSERT_EQ(assembled_result.iterations, 1);
    ASSERT_EQ(mf_result.iterations, 1);
    ASSERT_EQ(assembled_result.residual_history_count, 0);
    ASSERT_EQ(mf_result.residual_history_count, 0);
    ASSERT_TRUE(isnan(assembled_result.residual_norm));
    ASSERT_TRUE(isnan(mf_result.residual_norm));
    ASSERT_NEAR(assembled_history[0], -1.0, 0.0);
    ASSERT_NEAR(mf_history[0], -1.0, 0.0);
    ASSERT_NEAR(assembled_x[0], 0x1p600, 0.0);
    ASSERT_NEAR(mf_x[0], 0x1p600, 0.0);
    ASSERT_TRUE(assembled_x[1] > 0.0 && isfinite(assembled_x[1]));
    ASSERT_TRUE(mf_x[1] > 0.0 && isfinite(mf_x[1]));
    sparse_free(A);
}

static void test_cg_day4_preconditioner_classification_probe(void) {
    SparseMatrix *A = build_identity(2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    double b[] = {1.0, 2.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 0x1p-40};

    const cg_day4_preconditioner_mode_t modes[] = {
        CG_DAY4_PRECOND_POSITIVE,
        CG_DAY4_PRECOND_ZERO,
        CG_DAY4_PRECOND_NEGATIVE,
        CG_DAY4_PRECOND_NONFINITE,
    };
    const sparse_err_t frozen_statuses[] = {
        SPARSE_OK,
        SPARSE_ERR_NOT_CONVERGED,
        SPARSE_ERR_BADARG,
        SPARSE_ERR_NUMERIC,
    };
    idx_t discrepancies = 0;
    for (size_t mode_index = 0; mode_index < sizeof(modes) / sizeof(modes[0]); mode_index++) {
        double x[] = {0.0, 0.0};
        cg_day4_preconditioner_t state = {.mode = modes[mode_index]};
        sparse_iter_result_t result = {0};
        sparse_err_t status =
            sparse_solve_cg(A, b, x, &opts, cg_day4_precondition, &state, &result);
        ASSERT_EQ(state.calls, 1);
        if (status != frozen_statuses[mode_index])
            discrepancies++;
        if (modes[mode_index] == CG_DAY4_PRECOND_ZERO) {
            ASSERT_ERR(status, SPARSE_ERR_NOT_CONVERGED);
            ASSERT_TRUE(result.breakdown);
            ASSERT_NEAR(result.residual_norm, 1.0, 0.0);
        } else if (modes[mode_index] == CG_DAY4_PRECOND_NEGATIVE) {
            ASSERT_ERR(status, SPARSE_ERR_BADARG);
        } else if (modes[mode_index] == CG_DAY4_PRECOND_NONFINITE) {
            ASSERT_ERR(status, SPARSE_ERR_NUMERIC);
            ASSERT_TRUE(isnan(result.residual_norm));
        }

        double mf_x[] = {0.0, 0.0};
        cg_day4_operator_t identity = {.n = 2, .dense = {1.0, 0.0, 0.0, 1.0}};
        cg_day4_preconditioner_t mf_state = {.mode = modes[mode_index]};
        sparse_iter_result_t mf_result = {0};
        sparse_err_t mf_status = sparse_solve_cg_mf(cg_day4_matvec, &identity, 2, b, mf_x, &opts,
                                                    cg_day4_precondition, &mf_state, &mf_result);
        ASSERT_EQ(mf_state.calls, 1);
        if (mf_status != frozen_statuses[mode_index])
            discrepancies++;
        if (modes[mode_index] == CG_DAY4_PRECOND_ZERO) {
            ASSERT_ERR(mf_status, SPARSE_ERR_NOT_CONVERGED);
            ASSERT_TRUE(mf_result.breakdown);
        } else if (modes[mode_index] == CG_DAY4_PRECOND_NONFINITE) {
            ASSERT_ERR(mf_status, SPARSE_ERR_NUMERIC);
            ASSERT_TRUE(isnan(mf_result.residual_norm));
        }
    }
    /* Days 6 and 7 close the scalar assembled and matrix-free discrepancies. */
    ASSERT_EQ(discrepancies, 0);
    sparse_free(A);
}

static sparse_err_t cg_day6_solve_assembled(SparseMatrix *A, const double *b, double *x,
                                            const sparse_iter_opts_t *opts,
                                            cg_day4_preconditioner_t *preconditioner,
                                            sparse_iter_result_t *result,
                                            sparse_iter_handle_t *handle, int use_handle) {
    sparse_precond_fn fn = preconditioner ? cg_day4_precondition : NULL;
    return use_handle
               ? sparse_solve_cg_with_handle(A, b, x, opts, fn, preconditioner, result, handle)
               : sparse_solve_cg(A, b, x, opts, fn, preconditioner, result);
}

static void test_cg_day6_assembled_initial_recurrence_classification(void) {
    SparseMatrix *identity = build_identity(2);
    SparseMatrix *indefinite = sparse_create(1, 1);
    ASSERT_NOT_NULL(identity);
    ASSERT_NOT_NULL(indefinite);
    if (!identity || !indefinite) {
        sparse_free(identity);
        sparse_free(indefinite);
        return;
    }
    REQUIRE_OK(sparse_insert(indefinite, 0, 0, -1.0));

    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_cg(&handle, 2));
    for (int use_handle = 0; use_handle <= 1; use_handle++) {
        double b[] = {1.0, 2.0};
        sparse_iter_opts_t opts = {.max_iter = 2, .tol = 0x1p-40};

        double negative_x[] = {0.0, 0.0};
        cg_day4_preconditioner_t negative = {.mode = CG_DAY4_PRECOND_NEGATIVE};
        sparse_iter_result_t negative_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(identity, b, negative_x, &opts, &negative,
                                           &negative_result, &handle, use_handle),
                   SPARSE_ERR_BADARG);
        ASSERT_EQ(negative.calls, 1);

        double zero_x[] = {0.0, 0.0};
        double history[] = {-1.0, -1.0};
        cg_oracle_trace_t trace = {.progress_phase_matches = 1};
        sparse_iter_opts_t zero_opts = opts;
        zero_opts.callback = cg_oracle_callback;
        zero_opts.callback_ctx = &trace;
        zero_opts.progress_cb = cg_oracle_progress_callback;
        zero_opts.progress_user = &trace;
        zero_opts.residual_history = history;
        zero_opts.residual_history_len = 2;
        cg_day4_preconditioner_t zero = {.mode = CG_DAY4_PRECOND_ZERO};
        sparse_iter_result_t zero_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(identity, b, zero_x, &zero_opts, &zero, &zero_result,
                                           &handle, use_handle),
                   SPARSE_ERR_NOT_CONVERGED);
        ASSERT_EQ(zero.calls, 1);
        ASSERT_EQ(zero_result.iterations, 0);
        ASSERT_TRUE(zero_result.breakdown);
        ASSERT_EQ(zero_result.residual_history_count, 0);
        ASSERT_EQ(trace.callback_calls, 0);
        ASSERT_EQ(trace.progress_calls, 0);
        ASSERT_NEAR(zero_result.residual_norm, 1.0, 0.0);

        double indefinite_b[] = {1.0}, indefinite_x[] = {0.0};
        double indefinite_history[] = {-1.0};
        cg_oracle_trace_t indefinite_trace = {.progress_phase_matches = 1};
        sparse_iter_opts_t indefinite_opts = {
            .max_iter = 2,
            .tol = 0x1p-40,
            .callback = cg_oracle_callback,
            .callback_ctx = &indefinite_trace,
            .progress_cb = cg_oracle_progress_callback,
            .progress_user = &indefinite_trace,
            .residual_history = indefinite_history,
            .residual_history_len = 1,
        };
        sparse_iter_result_t indefinite_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(indefinite, indefinite_b, indefinite_x, &indefinite_opts,
                                           NULL, &indefinite_result, &handle, use_handle),
                   SPARSE_ERR_NOT_CONVERGED);
        ASSERT_EQ(indefinite_result.iterations, 0);
        ASSERT_TRUE(indefinite_result.breakdown);
        ASSERT_EQ(indefinite_result.residual_history_count, 0);
        ASSERT_EQ(indefinite_trace.callback_calls, 1);
        ASSERT_EQ(indefinite_trace.callback_iterations[0], 0);
        ASSERT_EQ(indefinite_trace.progress_calls, 1);
        ASSERT_EQ(indefinite_trace.progress_steps[0], 0);
        ASSERT_NEAR(indefinite_result.residual_norm, 1.0, 0.0);

        /* A hard-error solve must not poison a reusable handle. */
        double recovery_x[] = {0.0, 0.0};
        cg_day4_preconditioner_t recovery = {.mode = CG_DAY4_PRECOND_POSITIVE};
        sparse_iter_result_t recovery_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(identity, b, recovery_x, &opts, &recovery,
                                           &recovery_result, &handle, use_handle),
                   SPARSE_OK);
        ASSERT_TRUE(recovery_result.converged);
        ASSERT_EQ(recovery_result.iterations, 1);
    }
    sparse_iter_handle_free(&handle);
    sparse_free(indefinite);
    sparse_free(identity);
}

static void test_cg_day6_assembled_completed_step_terminals(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    REQUIRE_OK(sparse_insert(A, 1, 1, 2.0));

    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_cg(&handle, 2));
    for (int use_handle = 0; use_handle <= 1; use_handle++) {
        const double b[] = {1.0, 1.0};

        double stagnation_x[] = {0.0, 0.0};
        double stagnation_history[] = {-1.0, -1.0};
        cg_oracle_trace_t stagnation_trace = {.progress_phase_matches = 1};
        cg_day4_preconditioner_t stagnation_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
        sparse_iter_opts_t stagnation_opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .stagnation_window = 1,
            .callback = cg_oracle_callback,
            .callback_ctx = &stagnation_trace,
            .progress_cb = cg_oracle_progress_callback,
            .progress_user = &stagnation_trace,
            .residual_history = stagnation_history,
            .residual_history_len = 2,
        };
        sparse_iter_result_t stagnation_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(A, b, stagnation_x, &stagnation_opts,
                                           &stagnation_precond, &stagnation_result, &handle,
                                           use_handle),
                   SPARSE_ERR_NOT_CONVERGED);
        ASSERT_EQ(stagnation_result.iterations, 1);
        ASSERT_TRUE(stagnation_result.stagnated);
        ASSERT_FALSE(stagnation_result.breakdown);
        ASSERT_EQ(stagnation_result.residual_history_count, 1);
        ASSERT_EQ(stagnation_precond.calls, 1);
        ASSERT_EQ(stagnation_trace.callback_calls, 1);
        ASSERT_EQ(stagnation_trace.callback_iterations[0], 0);
        ASSERT_EQ(stagnation_trace.progress_calls, 1);
        ASSERT_EQ(stagnation_trace.progress_steps[0], 0);
        ASSERT_NEAR(stagnation_result.residual_norm, 1.0 / 3.0, 1e-15);

        double breakdown_x[] = {0.0, 0.0};
        double breakdown_history[] = {-1.0, -1.0};
        cg_oracle_trace_t breakdown_trace = {.progress_phase_matches = 1};
        cg_day4_preconditioner_t breakdown_precond = {
            .mode = CG_DAY6_PRECOND_ZERO_AFTER_FIRST,
        };
        sparse_iter_opts_t breakdown_opts = stagnation_opts;
        breakdown_opts.stagnation_window = 0;
        breakdown_opts.callback_ctx = &breakdown_trace;
        breakdown_opts.progress_user = &breakdown_trace;
        breakdown_opts.residual_history = breakdown_history;
        sparse_iter_result_t breakdown_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(A, b, breakdown_x, &breakdown_opts, &breakdown_precond,
                                           &breakdown_result, &handle, use_handle),
                   SPARSE_ERR_NOT_CONVERGED);
        ASSERT_EQ(breakdown_result.iterations, 1);
        ASSERT_FALSE(breakdown_result.stagnated);
        ASSERT_TRUE(breakdown_result.breakdown);
        ASSERT_EQ(breakdown_result.residual_history_count, 1);
        ASSERT_EQ(breakdown_precond.calls, 2);
        ASSERT_EQ(breakdown_trace.callback_calls, 1);
        ASSERT_EQ(breakdown_trace.progress_calls, 1);
        ASSERT_NEAR(breakdown_result.residual_norm, 1.0 / 3.0, 1e-15);

        double numeric_x[] = {0.0, 0.0};
        double numeric_history[] = {-1.0, -1.0};
        cg_day4_preconditioner_t numeric_precond = {
            .mode = CG_DAY6_PRECOND_NONFINITE_AFTER_FIRST,
        };
        sparse_iter_opts_t numeric_opts = breakdown_opts;
        numeric_opts.callback = NULL;
        numeric_opts.callback_ctx = NULL;
        numeric_opts.progress_cb = NULL;
        numeric_opts.progress_user = NULL;
        numeric_opts.residual_history = numeric_history;
        sparse_iter_result_t numeric_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(A, b, numeric_x, &numeric_opts, &numeric_precond,
                                           &numeric_result, &handle, use_handle),
                   SPARSE_ERR_NUMERIC);
        ASSERT_EQ(numeric_result.iterations, 1);
        ASSERT_EQ(numeric_result.residual_history_count, 1);
        ASSERT_TRUE(isnan(numeric_result.residual_norm));
        ASSERT_EQ(numeric_precond.calls, 2);

        double recovery_x[] = {0.0, 0.0};
        cg_day4_preconditioner_t recovery_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
        sparse_iter_opts_t recovery_opts = {.max_iter = 2, .tol = 0x1p-40};
        sparse_iter_result_t recovery_result = {0};
        ASSERT_ERR(cg_day6_solve_assembled(A, b, recovery_x, &recovery_opts, &recovery_precond,
                                           &recovery_result, &handle, use_handle),
                   SPARSE_OK);
        ASSERT_TRUE(recovery_result.converged);
        ASSERT_EQ(recovery_result.iterations, 2);
    }
    sparse_iter_handle_free(&handle);
    sparse_free(A);
}

static void test_cg_day7_mf_initial_recurrence_classification(void) {
    const double b[] = {1.0, 2.0};
    sparse_iter_opts_t opts = {.max_iter = 2, .tol = 0x1p-40};

    double negative_x[] = {0.0, 0.0};
    cg_day4_operator_t negative_op = {.n = 2, .dense = {1.0, 0.0, 0.0, 1.0}};
    cg_day4_preconditioner_t negative = {.mode = CG_DAY4_PRECOND_NEGATIVE};
    sparse_iter_result_t negative_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &negative_op, 2, b, negative_x, &opts,
                                  cg_day4_precondition, &negative, &negative_result),
               SPARSE_ERR_BADARG);
    ASSERT_EQ(negative.calls, 1);
    ASSERT_EQ(negative_op.calls, 1);

    double zero_x[] = {0.0, 0.0};
    double zero_history[] = {-1.0, -1.0};
    cg_oracle_trace_t zero_trace = {.progress_phase_matches = 1};
    cg_day4_operator_t zero_op = {.n = 2, .dense = {1.0, 0.0, 0.0, 1.0}};
    cg_day4_preconditioner_t zero = {.mode = CG_DAY4_PRECOND_ZERO};
    sparse_iter_opts_t zero_opts = opts;
    zero_opts.callback = cg_oracle_callback;
    zero_opts.callback_ctx = &zero_trace;
    zero_opts.progress_cb = cg_oracle_progress_callback;
    zero_opts.progress_user = &zero_trace;
    zero_opts.residual_history = zero_history;
    zero_opts.residual_history_len = 2;
    sparse_iter_result_t zero_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &zero_op, 2, b, zero_x, &zero_opts,
                                  cg_day4_precondition, &zero, &zero_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(zero.calls, 1);
    ASSERT_EQ(zero_op.calls, 2);
    ASSERT_EQ(zero_result.iterations, 0);
    ASSERT_TRUE(zero_result.breakdown);
    ASSERT_EQ(zero_result.residual_history_count, 0);
    ASSERT_EQ(zero_trace.callback_calls, 0);
    ASSERT_EQ(zero_trace.progress_calls, 0);
    ASSERT_NEAR(zero_result.residual_norm, 1.0, 0.0);

    const double indefinite_b[] = {1.0};
    double indefinite_x[] = {0.0};
    double indefinite_history[] = {-1.0};
    cg_oracle_trace_t indefinite_trace = {.progress_phase_matches = 1};
    cg_day4_operator_t indefinite_op = {.n = 1, .dense = {-1.0}};
    sparse_iter_opts_t indefinite_opts = {
        .max_iter = 2,
        .tol = 0x1p-40,
        .callback = cg_oracle_callback,
        .callback_ctx = &indefinite_trace,
        .progress_cb = cg_oracle_progress_callback,
        .progress_user = &indefinite_trace,
        .residual_history = indefinite_history,
        .residual_history_len = 1,
    };
    sparse_iter_result_t indefinite_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &indefinite_op, 1, indefinite_b, indefinite_x,
                                  &indefinite_opts, NULL, NULL, &indefinite_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(indefinite_op.calls, 3);
    ASSERT_EQ(indefinite_result.iterations, 0);
    ASSERT_TRUE(indefinite_result.breakdown);
    ASSERT_EQ(indefinite_result.residual_history_count, 0);
    ASSERT_EQ(indefinite_trace.callback_calls, 1);
    ASSERT_EQ(indefinite_trace.callback_iterations[0], 0);
    ASSERT_EQ(indefinite_trace.progress_calls, 1);
    ASSERT_EQ(indefinite_trace.progress_steps[0], 0);
    ASSERT_NEAR(indefinite_result.residual_norm, 1.0, 0.0);
}

static void test_cg_day7_mf_completed_step_terminals(void) {
    const double b[] = {1.0, 1.0};
    const double diagonal[] = {1.0, 0.0, 0.0, 2.0};

    double stagnation_x[] = {0.0, 0.0};
    double stagnation_history[] = {-1.0, -1.0};
    cg_oracle_trace_t stagnation_trace = {.progress_phase_matches = 1};
    cg_day4_operator_t stagnation_op = {.n = 2, .dense = {1.0, 0.0, 0.0, 2.0}};
    cg_day4_preconditioner_t stagnation_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
    sparse_iter_opts_t stagnation_opts = {
        .max_iter = 4,
        .tol = 0x1p-50,
        .stagnation_window = 1,
        .callback = cg_oracle_callback,
        .callback_ctx = &stagnation_trace,
        .progress_cb = cg_oracle_progress_callback,
        .progress_user = &stagnation_trace,
        .residual_history = stagnation_history,
        .residual_history_len = 2,
    };
    sparse_iter_result_t stagnation_result = {0};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &stagnation_op, 2, b, stagnation_x,
                                  &stagnation_opts, cg_day4_precondition, &stagnation_precond,
                                  &stagnation_result),
               SPARSE_ERR_NOT_CONVERGED);
    ASSERT_EQ(stagnation_result.iterations, 1);
    ASSERT_TRUE(stagnation_result.stagnated);
    ASSERT_FALSE(stagnation_result.breakdown);
    ASSERT_EQ(stagnation_result.residual_history_count, 1);
    ASSERT_EQ(stagnation_precond.calls, 1);
    ASSERT_EQ(stagnation_op.calls, 3);
    ASSERT_EQ(stagnation_trace.callback_calls, 1);
    ASSERT_EQ(stagnation_trace.callback_iterations[0], 0);
    ASSERT_EQ(stagnation_trace.progress_calls, 1);
    ASSERT_EQ(stagnation_trace.progress_steps[0], 0);
    ASSERT_NEAR(stagnation_result.residual_norm, 1.0 / 3.0, 1e-15);

    const cg_day4_preconditioner_mode_t terminal_modes[] = {
        CG_DAY6_PRECOND_ZERO_AFTER_FIRST,
        CG_DAY7_PRECOND_NEGATIVE_AFTER_FIRST,
        CG_DAY6_PRECOND_NONFINITE_AFTER_FIRST,
    };
    const sparse_err_t terminal_statuses[] = {
        SPARSE_ERR_NOT_CONVERGED,
        SPARSE_ERR_BADARG,
        SPARSE_ERR_NUMERIC,
    };
    for (size_t i = 0; i < sizeof(terminal_modes) / sizeof(terminal_modes[0]); i++) {
        double x[] = {0.0, 0.0};
        double history[] = {-1.0, -1.0};
        cg_day4_operator_t op = {.n = 2};
        for (size_t entry = 0; entry < 4; entry++)
            op.dense[entry] = diagonal[entry];
        cg_day4_preconditioner_t precond = {.mode = terminal_modes[i]};
        sparse_iter_opts_t opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .residual_history = history,
            .residual_history_len = 2,
        };
        sparse_iter_result_t result = {0};
        ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &op, 2, b, x, &opts, cg_day4_precondition,
                                      &precond, &result),
                   terminal_statuses[i]);
        ASSERT_EQ(precond.calls, 2);
        if (terminal_modes[i] == CG_DAY6_PRECOND_ZERO_AFTER_FIRST) {
            ASSERT_EQ(result.iterations, 1);
            ASSERT_EQ(result.residual_history_count, 1);
            ASSERT_TRUE(result.breakdown);
            ASSERT_EQ(op.calls, 3);
            ASSERT_NEAR(result.residual_norm, 1.0 / 3.0, 1e-15);
        } else if (terminal_modes[i] == CG_DAY7_PRECOND_NEGATIVE_AFTER_FIRST) {
            ASSERT_EQ(op.calls, 2);
            ASSERT_NEAR(x[0], 2.0 / 3.0, 1e-15);
            ASSERT_NEAR(x[1], 2.0 / 3.0, 1e-15);
        } else {
            ASSERT_EQ(result.iterations, 1);
            ASSERT_EQ(result.residual_history_count, 1);
            ASSERT_EQ(op.calls, 2);
            ASSERT_TRUE(isnan(result.residual_norm));
        }
    }
}

static void test_cg_day7_mf_callback_error_propagation(void) {
    const double b[] = {1.0, 1.0};
    sparse_iter_opts_t opts = {.max_iter = 1, .tol = 0x1p-50};

    for (idx_t failed_call = 1; failed_call <= 3; failed_call++) {
        double x[] = {0.0, 0.0};
        cg_day4_operator_t op = {
            .n = 2,
            .dense = {1.0, 0.0, 0.0, 2.0},
            .fail_on_call = failed_call,
            .fail_status = SPARSE_ERR_SHAPE,
        };
        cg_day4_preconditioner_t precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
        sparse_iter_result_t result = {.iterations = 99, .converged = 1};
        ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &op, 2, b, x, &opts, cg_day4_precondition,
                                      &precond, &result),
                   SPARSE_ERR_SHAPE);
        ASSERT_EQ(op.calls, failed_call);
        ASSERT_EQ(precond.calls, failed_call == 1 ? 0 : 1);
        ASSERT_EQ(result.iterations, 0);
        ASSERT_FALSE(result.converged);
    }

    double precond_x[] = {0.0, 0.0};
    cg_day4_operator_t precond_op = {.n = 2, .dense = {1.0, 0.0, 0.0, 2.0}};
    cg_day4_preconditioner_t failing_precond = {.mode = CG_DAY7_PRECOND_ERROR_AFTER_FIRST};
    sparse_iter_opts_t precond_opts = {.max_iter = 4, .tol = 0x1p-50};
    sparse_iter_result_t precond_result = {.iterations = 99, .converged = 1};
    ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &precond_op, 2, b, precond_x, &precond_opts,
                                  cg_day4_precondition, &failing_precond, &precond_result),
               SPARSE_ERR_SHAPE);
    ASSERT_EQ(precond_op.calls, 2);
    ASSERT_EQ(failing_precond.calls, 2);
    ASSERT_EQ(precond_result.iterations, 0);
    ASSERT_FALSE(precond_result.converged);
}

static void test_cg_day7_assembled_mf_differential(void) {
    SparseMatrix *A = sparse_create(2, 2);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;
    REQUIRE_OK(sparse_insert(A, 0, 0, 1.0));
    REQUIRE_OK(sparse_insert(A, 1, 1, 2.0));

    const cg_day4_preconditioner_mode_t modes[] = {
        CG_DAY4_PRECOND_POSITIVE,
        CG_DAY4_PRECOND_POSITIVE,
        CG_DAY4_PRECOND_ZERO,
    };
    const idx_t stagnation_windows[] = {0, 1, 0};
    for (size_t case_index = 0; case_index < sizeof(modes) / sizeof(modes[0]); case_index++) {
        const double b[] = {1.0, 1.0};
        double assembled_x[] = {0.0, 0.0}, mf_x[] = {0.0, 0.0};
        double assembled_history[] = {-1.0, -1.0, -1.0, -1.0};
        double mf_history[] = {-1.0, -1.0, -1.0, -1.0};
        cg_oracle_trace_t assembled_trace = {.progress_phase_matches = 1};
        cg_oracle_trace_t mf_trace = {.progress_phase_matches = 1};
        cg_day4_preconditioner_t assembled_precond = {.mode = modes[case_index]};
        cg_day4_preconditioner_t mf_precond = {.mode = modes[case_index]};
        cg_day4_operator_t op = {.n = 2, .dense = {1.0, 0.0, 0.0, 2.0}};
        sparse_iter_opts_t assembled_opts = {
            .max_iter = 4,
            .tol = 0x1p-50,
            .stagnation_window = stagnation_windows[case_index],
            .callback = cg_oracle_callback,
            .callback_ctx = &assembled_trace,
            .progress_cb = cg_oracle_progress_callback,
            .progress_user = &assembled_trace,
            .residual_history = assembled_history,
            .residual_history_len = 4,
        };
        sparse_iter_opts_t mf_opts = assembled_opts;
        mf_opts.callback_ctx = &mf_trace;
        mf_opts.progress_user = &mf_trace;
        mf_opts.residual_history = mf_history;
        sparse_iter_result_t assembled_result = {0}, mf_result = {0};

        sparse_err_t assembled_status =
            sparse_solve_cg(A, b, assembled_x, &assembled_opts, cg_day4_precondition,
                            &assembled_precond, &assembled_result);
        sparse_err_t mf_status = sparse_solve_cg_mf(cg_day4_matvec, &op, 2, b, mf_x, &mf_opts,
                                                    cg_day4_precondition, &mf_precond, &mf_result);

        ASSERT_ERR(mf_status, assembled_status);
        ASSERT_EQ(mf_result.iterations, assembled_result.iterations);
        ASSERT_EQ(mf_result.converged, assembled_result.converged);
        ASSERT_EQ(mf_result.stagnated, assembled_result.stagnated);
        ASSERT_EQ(mf_result.breakdown, assembled_result.breakdown);
        ASSERT_EQ(mf_result.residual_history_count, assembled_result.residual_history_count);
        ASSERT_NEAR(mf_result.residual_norm, assembled_result.residual_norm, 1e-15);
        ASSERT_EQ(mf_precond.calls, assembled_precond.calls);
        ASSERT_EQ(mf_trace.callback_calls, assembled_trace.callback_calls);
        ASSERT_EQ(mf_trace.progress_calls, assembled_trace.progress_calls);
        for (idx_t i = 0; i < assembled_trace.callback_calls; i++)
            ASSERT_EQ(mf_trace.callback_iterations[i], assembled_trace.callback_iterations[i]);
        for (idx_t i = 0; i < assembled_trace.progress_calls; i++)
            ASSERT_EQ(mf_trace.progress_steps[i], assembled_trace.progress_steps[i]);
        for (idx_t i = 0; i < assembled_result.residual_history_count; i++)
            ASSERT_NEAR(mf_history[i], assembled_history[i], 1e-15);
        for (idx_t i = 0; i < 2; i++)
            ASSERT_NEAR(mf_x[i], assembled_x[i], 1e-15);
    }
    sparse_free(A);
}

static void test_cg_day5_shared_option_validation(void) {
    SparseMatrix *A = build_identity(1);
    ASSERT_NOT_NULL(A);
    if (!A)
        return;

    const sparse_iter_opts_t invalid_opts[] = {
        {.max_iter = 1, .tol = NAN},
        {.max_iter = 1, .tol = INFINITY},
        {.max_iter = 1, .tol = -INFINITY},
        {.max_iter = -1, .tol = 1e-10},
    };
    for (size_t i = 0; i < sizeof(invalid_opts) / sizeof(invalid_opts[0]); i++) {
        double b[] = {1.0}, assembled_x[] = {0.25}, mf_x[] = {0.25};
        cg_day4_preconditioner_t assembled_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
        cg_day4_preconditioner_t mf_precond = {.mode = CG_DAY4_PRECOND_POSITIVE};
        cg_day4_operator_t op = {.n = 1, .dense = {1.0}};
        sparse_iter_result_t assembled_result = {.converged = 1};
        sparse_iter_result_t mf_result = {.converged = 1};

        ASSERT_ERR(sparse_solve_cg(A, b, assembled_x, &invalid_opts[i], cg_day4_precondition,
                                   &assembled_precond, &assembled_result),
                   SPARSE_ERR_BADARG);
        ASSERT_ERR(sparse_solve_cg_mf(cg_day4_matvec, &op, 1, b, mf_x, &invalid_opts[i],
                                      cg_day4_precondition, &mf_precond, &mf_result),
                   SPARSE_ERR_BADARG);
        ASSERT_EQ(assembled_precond.calls, 0);
        ASSERT_EQ(mf_precond.calls, 0);
        ASSERT_EQ(op.calls, 0);
        ASSERT_NEAR(assembled_x[0], 0.25, 0.0);
        ASSERT_NEAR(mf_x[0], 0.25, 0.0);
    }
    sparse_free(A);
}

#endif
