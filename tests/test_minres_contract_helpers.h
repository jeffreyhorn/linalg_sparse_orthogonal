#ifndef TEST_MINRES_CONTRACT_HELPERS_H
#define TEST_MINRES_CONTRACT_HELPERS_H

#define MINRES_ORACLE_MAX_N 4
#define MINRES_ORACLE_MAX_STEPS 8

typedef struct {
    const char *name;
    idx_t n;
    double dense[MINRES_ORACLE_MAX_N * MINRES_ORACLE_MAX_N];
    double b[MINRES_ORACLE_MAX_N];
    double x0[MINRES_ORACLE_MAX_N];
    double expected_x[MINRES_ORACLE_MAX_N];
    idx_t max_iter;
    double tol;
    sparse_err_t expected_status;
    idx_t expected_iterations;
    int expected_converged;
    int expected_breakdown;
    int expected_stagnated;
    idx_t expected_preconditioner_calls;
    double expected_relative_residual;
} minres_oracle_fixture_t;

typedef struct {
    idx_t preconditioner_calls;
    idx_t callback_calls;
    idx_t callback_iterations[MINRES_ORACLE_MAX_STEPS];
    double callback_residuals[MINRES_ORACLE_MAX_STEPS];
    idx_t progress_calls;
    idx_t progress_steps[MINRES_ORACLE_MAX_STEPS];
    idx_t progress_totals[MINRES_ORACLE_MAX_STEPS];
    int callback_solver_matches;
    int progress_phase_matches;
} minres_oracle_trace_t;

typedef struct {
    sparse_err_t status;
    sparse_iter_result_t result;
    idx_t preconditioner_calls;
    idx_t callback_calls;
    idx_t progress_calls;
    idx_t history_count;
    double independent_relative_residual;
} minres_oracle_observation_t;

static const minres_oracle_fixture_t minres_oracle_fixtures[] = {
    {
        .name = "zero-rhs",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 1.0},
        .x0 = {3.0, -4.0},
        .max_iter = 4,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_converged = 1,
    },
    {
        .name = "already-converged",
        .n = 2,
        .dense = {4.0, 1.0, 1.0, 3.0},
        .b = {6.0, 7.0},
        .x0 = {1.0, 2.0},
        .expected_x = {1.0, 2.0},
        .max_iter = 4,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_converged = 1,
    },
    {
        .name = "zero-budget",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 1.0},
        .b = {1.0, 2.0},
        .max_iter = 0,
        .tol = 1e-14,
        .expected_status = SPARSE_ERR_NOT_CONVERGED,
        .expected_relative_residual = 1.0,
    },
    {
        .name = "identity-one-step",
        .n = 3,
        .dense = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
        .b = {1.0, 2.0, 3.0},
        .expected_x = {1.0, 2.0, 3.0},
        .max_iter = 3,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_iterations = 1,
        .expected_converged = 1,
        .expected_preconditioner_calls = 2,
    },
    {
        .name = "negative-one-dimensional",
        .n = 1,
        .dense = {-2.0},
        .b = {4.0},
        .expected_x = {-2.0},
        .max_iter = 3,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_iterations = 1,
        .expected_converged = 1,
        .expected_preconditioner_calls = 2,
    },
    {
        .name = "one-step-budget",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 2.0},
        .b = {1.0, 1.0},
        .expected_x = {0.6, 0.6},
        .max_iter = 1,
        .tol = 1e-14,
        .expected_status = SPARSE_ERR_NOT_CONVERGED,
        .expected_iterations = 1,
        .expected_preconditioner_calls = 2,
        .expected_relative_residual = 0.31622776601683794,
    },
    {
        .name = "diagonal-two-step",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 2.0},
        .b = {1.0, 1.0},
        .expected_x = {1.0, 0.5},
        .max_iter = 4,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 2,
        .expected_converged = 1,
        .expected_preconditioner_calls = 3,
    },
    {
        .name = "tridiagonal-three-step",
        .n = 3,
        .dense = {4.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 4.0},
        .b = {2.0, 4.0, 10.0},
        .expected_x = {1.0, 2.0, 3.0},
        .max_iter = 5,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 3,
        .expected_converged = 1,
        .expected_preconditioner_calls = 4,
    },
    {
        .name = "symmetric-indefinite-diagonal",
        .n = 2,
        .dense = {-2.0, 0.0, 0.0, 3.0},
        .b = {-2.0, 6.0},
        .expected_x = {1.0, 2.0},
        .max_iter = 4,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 2,
        .expected_converged = 1,
        .expected_preconditioner_calls = 3,
    },
    {
        .name = "kkt-three-step",
        .n = 3,
        .dense = {2.0, 0.0, 1.0, 0.0, 3.0, 1.0, 1.0, 1.0, 0.0},
        .b = {4.0, -1.0, 0.0},
        .expected_x = {1.0, -1.0, 2.0},
        .max_iter = 5,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 3,
        .expected_converged = 1,
        .expected_preconditioner_calls = 4,
    },
    {
        .name = "consistent-semidefinite",
        .n = 2,
        .dense = {2.0, 0.0, 0.0, 0.0},
        .b = {1.0, 0.0},
        .expected_x = {0.5, 0.0},
        .max_iter = 3,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_iterations = 1,
        .expected_converged = 1,
        .expected_preconditioner_calls = 2,
    },
    {
        .name = "consistent-singular-indefinite",
        .n = 3,
        .dense = {-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0},
        .b = {-1.0, 0.0, 2.0},
        .expected_x = {1.0, 0.0, 1.0},
        .max_iter = 4,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 2,
        .expected_converged = 1,
        .expected_preconditioner_calls = 3,
    },
};

static SparseMatrix *minres_oracle_build_matrix(const minres_oracle_fixture_t *fixture) {
    SparseMatrix *A = sparse_create(fixture->n, fixture->n);
    if (!A)
        return NULL;
    for (idx_t row = 0; row < fixture->n; row++) {
        for (idx_t col = 0; col < fixture->n; col++) {
            size_t offset = (size_t)row * (size_t)fixture->n + (size_t)col;
            double value = fixture->dense[offset];
            if (value != 0.0 && sparse_insert(A, row, col, value) != SPARSE_OK) {
                sparse_free(A);
                return NULL;
            }
        }
    }
    return A;
}

static double minres_oracle_relative_residual(const minres_oracle_fixture_t *fixture,
                                              const double *x) {
    long double residual_squared = 0.0L;
    long double rhs_squared = 0.0L;
    for (idx_t row = 0; row < fixture->n; row++) {
        long double ax = 0.0L;
        for (idx_t col = 0; col < fixture->n; col++) {
            size_t offset = (size_t)row * (size_t)fixture->n + (size_t)col;
            ax += (long double)fixture->dense[offset] * (long double)x[col];
        }
        long double residual = (long double)fixture->b[row] - ax;
        residual_squared += residual * residual;
        rhs_squared += (long double)fixture->b[row] * (long double)fixture->b[row];
    }
    if (rhs_squared == 0.0L)
        return residual_squared == 0.0L ? 0.0 : INFINITY;
    return (double)sqrtl(residual_squared / rhs_squared);
}

static sparse_err_t minres_oracle_identity_preconditioner(const void *ctx, idx_t n, const double *r,
                                                          double *z) {
    minres_oracle_trace_t *trace = (minres_oracle_trace_t *)ctx;
    trace->preconditioner_calls++;
    for (idx_t i = 0; i < n; i++)
        z[i] = r[i];
    return SPARSE_OK;
}

static void minres_oracle_callback(const sparse_iter_progress_t *progress, void *ctx) {
    minres_oracle_trace_t *trace = (minres_oracle_trace_t *)ctx;
    idx_t call = trace->callback_calls;
    if (call < MINRES_ORACLE_MAX_STEPS) {
        trace->callback_iterations[call] = progress->iteration;
        trace->callback_residuals[call] = progress->residual_norm;
    }
    if (strcmp(progress->solver, "MINRES") != 0)
        trace->callback_solver_matches = 0;
    trace->callback_calls++;
}

static int minres_oracle_progress_callback(const sparse_progress_t *progress, void *ctx) {
    minres_oracle_trace_t *trace = (minres_oracle_trace_t *)ctx;
    idx_t call = trace->progress_calls;
    if (call < MINRES_ORACLE_MAX_STEPS) {
        trace->progress_steps[call] = progress->step;
        trace->progress_totals[call] = progress->total;
    }
    if (strcmp(progress->phase, "minres") != 0)
        trace->progress_phase_matches = 0;
    trace->progress_calls++;
    return 0;
}

static int minres_oracle_close(double actual, double expected, double abs_tol, double rel_tol) {
    if (!isfinite(actual) || !isfinite(expected))
        return 0;
    double scale = fmax(fabs(actual), fabs(expected));
    return fabs(actual - expected) <= abs_tol + rel_tol * scale;
}

static int minres_oracle_observation_matches(const minres_oracle_fixture_t *fixture,
                                             const minres_oracle_observation_t *observation) {
    int independent_residual_qualifies =
        fixture->expected_status == SPARSE_OK
            ? isfinite(observation->independent_relative_residual) &&
                  observation->independent_relative_residual <= fixture->tol
            : minres_oracle_close(observation->independent_relative_residual,
                                  fixture->expected_relative_residual, 1e-13, 1e-12);
    int reported_residual_qualifies =
        fixture->expected_status == SPARSE_OK
            ? isfinite(observation->result.residual_norm) &&
                  observation->result.residual_norm <= fixture->tol
            : minres_oracle_close(observation->result.residual_norm,
                                  fixture->expected_relative_residual, 1e-13, 1e-12);
    return observation->status == fixture->expected_status &&
           observation->result.iterations == fixture->expected_iterations &&
           observation->result.converged == fixture->expected_converged &&
           observation->result.breakdown == fixture->expected_breakdown &&
           observation->result.stagnated == fixture->expected_stagnated &&
           observation->preconditioner_calls == fixture->expected_preconditioner_calls &&
           observation->callback_calls == fixture->expected_iterations &&
           observation->progress_calls == fixture->expected_iterations &&
           observation->history_count == fixture->expected_iterations &&
           independent_residual_qualifies && reported_residual_qualifies &&
           minres_oracle_close(observation->result.residual_norm,
                               observation->independent_relative_residual, 1e-13, 1e-11);
}

static int minres_oracle_trace_matches(const minres_oracle_fixture_t *fixture,
                                       const minres_oracle_trace_t *trace, const double *history) {
    if (!trace->callback_solver_matches || !trace->progress_phase_matches ||
        trace->callback_calls != fixture->expected_iterations ||
        trace->progress_calls != fixture->expected_iterations)
        return 0;
    for (idx_t i = 0; i < fixture->expected_iterations; i++) {
        if (trace->callback_iterations[i] != i || trace->progress_steps[i] != i ||
            trace->progress_totals[i] != fixture->max_iter ||
            !isfinite(trace->callback_residuals[i]) || !isfinite(history[i]) ||
            trace->callback_residuals[i] != history[i])
            return 0;
    }
    return 1;
}

static void minres_oracle_check_run(const minres_oracle_fixture_t *fixture, SparseMatrix *A,
                                    sparse_iter_handle_t *handle, int use_handle) {
    double x[MINRES_ORACLE_MAX_N] = {0.0};
    double history[MINRES_ORACLE_MAX_STEPS] = {0.0};
    minres_oracle_trace_t trace = {.callback_solver_matches = 1, .progress_phase_matches = 1};
    sparse_iter_result_t result = {.iterations = 99,
                                   .residual_norm = NAN,
                                   .converged = 0,
                                   .stagnated = 1,
                                   .breakdown = 1,
                                   .residual_history_count = 99};
    memcpy(x, fixture->x0, (size_t)fixture->n * sizeof(double));

    sparse_iter_opts_t opts = {
        .max_iter = fixture->max_iter,
        .tol = fixture->tol,
        .residual_history = history,
        .residual_history_len = MINRES_ORACLE_MAX_STEPS,
        .callback = minres_oracle_callback,
        .callback_ctx = &trace,
        .progress_cb = minres_oracle_progress_callback,
        .progress_user = &trace,
    };
    sparse_err_t status =
        use_handle ? sparse_solve_minres_with_handle(A, fixture->b, x, &opts,
                                                     minres_oracle_identity_preconditioner, &trace,
                                                     &result, handle)
                   : sparse_solve_minres(A, fixture->b, x, &opts,
                                         minres_oracle_identity_preconditioner, &trace, &result);
    double independent_residual = minres_oracle_relative_residual(fixture, x);
    minres_oracle_observation_t observation = {
        .status = status,
        .result = result,
        .preconditioner_calls = trace.preconditioner_calls,
        .callback_calls = trace.callback_calls,
        .progress_calls = trace.progress_calls,
        .history_count = result.residual_history_count,
        .independent_relative_residual = independent_residual,
    };

    ASSERT_TRUE(minres_oracle_observation_matches(fixture, &observation));
    ASSERT_TRUE(minres_oracle_trace_matches(fixture, &trace, history));
    ASSERT_TRUE(isfinite(independent_residual));
    ASSERT_TRUE(isfinite(result.residual_norm));
    ASSERT_TRUE(minres_oracle_close(result.residual_norm, independent_residual, 1e-13, 1e-11));
    for (idx_t i = 0; i < fixture->n; i++)
        ASSERT_NEAR(x[i], fixture->expected_x[i], 1e-11);
}

static void test_minres_day3_symmetric_contract_oracle(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_minres(&handle, MINRES_ORACLE_MAX_N));

    size_t fixture_count = sizeof(minres_oracle_fixtures) / sizeof(minres_oracle_fixtures[0]);
    for (size_t fixture_index = 0; fixture_index < fixture_count; fixture_index++) {
        const minres_oracle_fixture_t *fixture = &minres_oracle_fixtures[fixture_index];
        SparseMatrix *A = minres_oracle_build_matrix(fixture);
        ASSERT_NOT_NULL(A);
        if (!A) {
            sparse_iter_handle_free(&handle);
            return;
        }
        minres_oracle_check_run(fixture, A, NULL, 0);
        minres_oracle_check_run(fixture, A, &handle, 1);
        sparse_free(A);
    }

    sparse_iter_handle_free(&handle);
}

static void test_minres_day3_oracle_rejects_mutations(void) {
    const minres_oracle_fixture_t *fixture = &minres_oracle_fixtures[3];
    minres_oracle_observation_t observation = {
        .status = SPARSE_OK,
        .result = {.iterations = 1,
                   .residual_norm = 0.0,
                   .converged = 1,
                   .residual_history_count = 1},
        .preconditioner_calls = 2,
        .callback_calls = 1,
        .progress_calls = 1,
        .history_count = 1,
        .independent_relative_residual = 0.0,
    };
    ASSERT_TRUE(minres_oracle_observation_matches(fixture, &observation));

    observation.status = SPARSE_ERR_NOT_CONVERGED;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.status = SPARSE_OK;
    observation.result.iterations++;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.result.iterations--;
    observation.result.converged = 0;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.result.converged = 1;
    observation.result.breakdown = 1;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.result.breakdown = 0;
    observation.result.stagnated = 1;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.result.stagnated = 0;
    observation.callback_calls = 0;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.callback_calls = 1;
    observation.progress_calls = 0;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.progress_calls = 1;
    observation.history_count = 0;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.history_count = 1;
    observation.independent_relative_residual = 1e-3;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.independent_relative_residual = NAN;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.independent_relative_residual = 0.0;
    observation.result.residual_norm = 5e-14;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));
    observation.result.residual_norm = NAN;
    ASSERT_FALSE(minres_oracle_observation_matches(fixture, &observation));

    double history[MINRES_ORACLE_MAX_STEPS] = {0.0};
    minres_oracle_trace_t trace = {
        .callback_calls = 1,
        .callback_iterations = {0},
        .callback_residuals = {0.0},
        .progress_calls = 1,
        .progress_steps = {0},
        .progress_totals = {3},
        .callback_solver_matches = 1,
        .progress_phase_matches = 1,
    };
    ASSERT_TRUE(minres_oracle_trace_matches(fixture, &trace, history));
    trace.callback_iterations[0] = 1;
    ASSERT_FALSE(minres_oracle_trace_matches(fixture, &trace, history));
    trace.callback_iterations[0] = 0;
    trace.progress_steps[0] = 1;
    ASSERT_FALSE(minres_oracle_trace_matches(fixture, &trace, history));
    trace.progress_steps[0] = 0;
    trace.callback_solver_matches = 0;
    ASSERT_FALSE(minres_oracle_trace_matches(fixture, &trace, history));
    trace.callback_solver_matches = 1;
    trace.callback_residuals[0] = NAN;
    ASSERT_FALSE(minres_oracle_trace_matches(fixture, &trace, history));
}

#endif
