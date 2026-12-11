#ifndef TEST_CG_CONTRACT_HELPERS_H
#define TEST_CG_CONTRACT_HELPERS_H

#define CG_ORACLE_MAX_N 4
#define CG_ORACLE_MAX_STEPS 8

typedef struct {
    const char *name;
    idx_t n;
    double dense[CG_ORACLE_MAX_N * CG_ORACLE_MAX_N];
    double b[CG_ORACLE_MAX_N];
    double x0[CG_ORACLE_MAX_N];
    double expected_x[CG_ORACLE_MAX_N];
    idx_t max_iter;
    double tol;
    sparse_err_t expected_status;
    idx_t expected_iterations;
    double expected_relative_residual;
} cg_oracle_fixture_t;

typedef struct {
    idx_t preconditioner_calls;
    idx_t callback_calls;
    idx_t callback_iterations[CG_ORACLE_MAX_STEPS];
    double callback_residuals[CG_ORACLE_MAX_STEPS];
    idx_t progress_calls;
    idx_t progress_steps[CG_ORACLE_MAX_STEPS];
    idx_t progress_totals[CG_ORACLE_MAX_STEPS];
    int progress_phase_matches;
} cg_oracle_trace_t;

typedef struct {
    sparse_err_t status;
    sparse_iter_result_t result;
    idx_t preconditioner_calls;
    idx_t callback_calls;
    idx_t progress_calls;
    idx_t history_count;
    double independent_relative_residual;
} cg_oracle_observation_t;

static const cg_oracle_fixture_t cg_oracle_fixtures[] = {
    {
        .name = "zero-rhs",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 1.0},
        .max_iter = 4,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_iterations = 0,
        .expected_relative_residual = 0.0,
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
        .expected_iterations = 0,
        .expected_relative_residual = 0.0,
    },
    {
        .name = "zero-budget",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 1.0},
        .b = {1.0, 2.0},
        .max_iter = 0,
        .tol = 1e-14,
        .expected_status = SPARSE_ERR_NOT_CONVERGED,
        .expected_iterations = 0,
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
        .expected_relative_residual = 0.0,
    },
    {
        .name = "one-step-budget",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 2.0},
        .b = {1.0, 1.0},
        .expected_x = {2.0 / 3.0, 2.0 / 3.0},
        .max_iter = 1,
        .tol = 1e-14,
        .expected_status = SPARSE_ERR_NOT_CONVERGED,
        .expected_iterations = 1,
        .expected_relative_residual = 1.0 / 3.0,
    },
    {
        .name = "diagonal-two-step",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 2.0},
        .b = {1.0, 1.0},
        .expected_x = {1.0, 0.5},
        .max_iter = 4,
        .tol = 1e-14,
        .expected_status = SPARSE_OK,
        .expected_iterations = 2,
        .expected_relative_residual = 0.0,
    },
    {
        .name = "tridiagonal-four-step",
        .n = 4,
        .dense = {4.0, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0,
                  4.0},
        .b = {2.0, 4.0, 6.0, 13.0},
        .expected_x = {1.0, 2.0, 3.0, 4.0},
        .max_iter = 6,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 4,
        .expected_relative_residual = 0.0,
    },
    {
        .name = "ill-conditioned-two-step",
        .n = 2,
        .dense = {1.0, 0.0, 0.0, 0x1p-10},
        .b = {1.0, 0x1p-10},
        .expected_x = {1.0, 1.0},
        .max_iter = 4,
        .tol = 1e-13,
        .expected_status = SPARSE_OK,
        .expected_iterations = 2,
        .expected_relative_residual = 0.0,
    },
};

static SparseMatrix *cg_oracle_build_matrix(const cg_oracle_fixture_t *fixture) {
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

static double cg_oracle_relative_residual(const cg_oracle_fixture_t *fixture, const double *x) {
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
    return sqrt((double)(residual_squared / rhs_squared));
}

static sparse_err_t cg_oracle_identity_preconditioner(const void *ctx, idx_t n, const double *r,
                                                      double *z) {
    cg_oracle_trace_t *trace = (cg_oracle_trace_t *)ctx;
    trace->preconditioner_calls++;
    for (idx_t i = 0; i < n; i++)
        z[i] = r[i];
    return SPARSE_OK;
}

static void cg_oracle_callback(const sparse_iter_progress_t *progress, void *ctx) {
    cg_oracle_trace_t *trace = (cg_oracle_trace_t *)ctx;
    idx_t call = trace->callback_calls;
    if (call < CG_ORACLE_MAX_STEPS) {
        trace->callback_iterations[call] = progress->iteration;
        trace->callback_residuals[call] = progress->residual_norm;
    }
    if (strcmp(progress->solver, "CG") != 0)
        trace->progress_phase_matches = 0;
    trace->callback_calls++;
}

static int cg_oracle_progress_callback(const sparse_progress_t *progress, void *ctx) {
    cg_oracle_trace_t *trace = (cg_oracle_trace_t *)ctx;
    idx_t call = trace->progress_calls;
    if (call < CG_ORACLE_MAX_STEPS) {
        trace->progress_steps[call] = progress->step;
        trace->progress_totals[call] = progress->total;
    }
    if (strcmp(progress->phase, "cg") != 0)
        trace->progress_phase_matches = 0;
    trace->progress_calls++;
    return 0;
}

static int cg_oracle_observation_matches(const cg_oracle_fixture_t *fixture,
                                         const cg_oracle_observation_t *observation) {
    idx_t expected_calls = fixture->expected_iterations;
    int reported_residual_matches = isfinite(observation->result.residual_norm) &&
                                    fabs(observation->result.residual_norm -
                                         observation->independent_relative_residual) <= 1e-12;
    int residual_matches = fixture->expected_status == SPARSE_OK
                               ? isfinite(observation->independent_relative_residual) &&
                                     observation->independent_relative_residual <= fixture->tol
                               : fabs(observation->independent_relative_residual -
                                      fixture->expected_relative_residual) <= 1e-12;
    return observation->status == fixture->expected_status &&
           observation->result.iterations == fixture->expected_iterations &&
           observation->result.converged == (fixture->expected_status == SPARSE_OK) &&
           observation->result.stagnated == 0 && observation->result.breakdown == 0 &&
           observation->preconditioner_calls == expected_calls &&
           observation->callback_calls == expected_calls &&
           observation->progress_calls == expected_calls &&
           observation->history_count == expected_calls && residual_matches &&
           reported_residual_matches;
}

static int cg_oracle_trace_matches(const cg_oracle_fixture_t *fixture,
                                   const cg_oracle_trace_t *trace) {
    if (!trace->progress_phase_matches || trace->callback_calls != fixture->expected_iterations ||
        trace->progress_calls != fixture->expected_iterations)
        return 0;
    for (idx_t i = 0; i < fixture->expected_iterations; i++) {
        if (trace->callback_iterations[i] != i || trace->progress_steps[i] != i ||
            trace->progress_totals[i] != fixture->max_iter ||
            !isfinite(trace->callback_residuals[i]))
            return 0;
    }
    return 1;
}

static void cg_oracle_check_run(const cg_oracle_fixture_t *fixture, SparseMatrix *A,
                                sparse_iter_handle_t *handle, int use_handle) {
    double x[CG_ORACLE_MAX_N] = {0.0};
    double history[CG_ORACLE_MAX_STEPS] = {0.0};
    cg_oracle_trace_t trace = {.progress_phase_matches = 1};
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
        .residual_history_len = CG_ORACLE_MAX_STEPS,
        .callback = cg_oracle_callback,
        .callback_ctx = &trace,
        .progress_cb = cg_oracle_progress_callback,
        .progress_user = &trace,
    };
    sparse_err_t status = use_handle
                              ? sparse_solve_cg_with_handle(A, fixture->b, x, &opts,
                                                            cg_oracle_identity_preconditioner,
                                                            &trace, &result, handle)
                              : sparse_solve_cg(A, fixture->b, x, &opts,
                                                cg_oracle_identity_preconditioner, &trace, &result);
    double independent_residual = cg_oracle_relative_residual(fixture, x);
    cg_oracle_observation_t observation = {
        .status = status,
        .result = result,
        .preconditioner_calls = trace.preconditioner_calls,
        .callback_calls = trace.callback_calls,
        .progress_calls = trace.progress_calls,
        .history_count = result.residual_history_count,
        .independent_relative_residual = independent_residual,
    };

    ASSERT_TRUE(cg_oracle_observation_matches(fixture, &observation));
    ASSERT_TRUE(cg_oracle_trace_matches(fixture, &trace));
    ASSERT_TRUE(isfinite(independent_residual));
    ASSERT_TRUE(isfinite(result.residual_norm));
    ASSERT_TRUE(fabs(result.residual_norm - independent_residual) <= 1e-12);
    for (idx_t i = 0; i < fixture->n; i++)
        ASSERT_NEAR(x[i], fixture->expected_x[i], 1e-11);
    for (idx_t i = 0; i < fixture->expected_iterations; i++) {
        ASSERT_TRUE(isfinite(history[i]));
    }
}

static void test_cg_assembled_contract_oracle(void) {
    sparse_iter_handle_t handle = {0};
    REQUIRE_OK(sparse_iter_handle_prepare_cg(&handle, CG_ORACLE_MAX_N));

    size_t fixture_count = sizeof(cg_oracle_fixtures) / sizeof(cg_oracle_fixtures[0]);
    for (size_t fixture_index = 0; fixture_index < fixture_count; fixture_index++) {
        const cg_oracle_fixture_t *fixture = &cg_oracle_fixtures[fixture_index];
        SparseMatrix *A = cg_oracle_build_matrix(fixture);
        ASSERT_NOT_NULL(A);
        if (!A) {
            sparse_iter_handle_free(&handle);
            return;
        }
        cg_oracle_check_run(fixture, A, NULL, 0);
        cg_oracle_check_run(fixture, A, &handle, 1);
        sparse_free(A);
    }

    sparse_iter_handle_free(&handle);
}

static void test_cg_assembled_contract_oracle_rejects_mutations(void) {
    const cg_oracle_fixture_t *fixture = &cg_oracle_fixtures[3];
    cg_oracle_observation_t observation = {
        .status = SPARSE_OK,
        .result = {.iterations = 1,
                   .residual_norm = 0.0,
                   .converged = 1,
                   .residual_history_count = 1},
        .preconditioner_calls = 1,
        .callback_calls = 1,
        .progress_calls = 1,
        .history_count = 1,
        .independent_relative_residual = 0.0,
    };
    ASSERT_TRUE(cg_oracle_observation_matches(fixture, &observation));

    observation.result.iterations++;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.result.iterations--;
    observation.preconditioner_calls++;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.preconditioner_calls--;
    observation.callback_calls++;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.callback_calls--;
    observation.history_count = 0;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.history_count = 1;
    observation.independent_relative_residual = 1e-13;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.independent_relative_residual = 1e-3;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));

    observation.independent_relative_residual = 0.0;
    observation.result.residual_norm = NAN;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.result.residual_norm = 0.0;
    observation.result.stagnated = 1;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));
    observation.result.stagnated = 0;
    observation.result.breakdown = 1;
    ASSERT_FALSE(cg_oracle_observation_matches(fixture, &observation));

    cg_oracle_trace_t trace = {
        .callback_calls = 1,
        .callback_iterations = {0},
        .callback_residuals = {1.0},
        .progress_calls = 1,
        .progress_steps = {0},
        .progress_totals = {3},
        .progress_phase_matches = 1,
    };
    ASSERT_TRUE(cg_oracle_trace_matches(fixture, &trace));
    trace.callback_iterations[0] = 1;
    ASSERT_FALSE(cg_oracle_trace_matches(fixture, &trace));
    trace.callback_iterations[0] = 0;
    trace.progress_steps[0] = 1;
    ASSERT_FALSE(cg_oracle_trace_matches(fixture, &trace));
}

#endif
