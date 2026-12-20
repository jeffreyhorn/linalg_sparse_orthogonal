#ifndef TEST_CG_FROZEN_INVARIANTS_H
#define TEST_CG_FROZEN_INVARIANTS_H

/* Independent Day 2 rational inputs; no CG recurrence generates expectations.
 * JSON SHA256: b4cabbc7e23c1133939c58cb66926e6912f1e08b6d3c7e945961444cf92caea1 */
static const cg_oracle_fixture_t s232_frozen_cases[] = {
    {.name = "zero-rhs",
     .n = 2,
     .dense = {1.0, 0.0, 0.0, 1.0},
     .b = {0.0, 0.0},
     .x0 = {3.0, -2.0},
     .expected_x = {0.0, 0.0},
     .max_iter = 4,
     .tol = 1e-14,
     .expected_status = SPARSE_OK,
     .expected_iterations = 0,
     .expected_relative_residual = 0.0},
    {.name = "already-converged",
     .n = 2,
     .dense = {4.0, 1.0, 1.0, 3.0},
     .b = {6.0, 7.0},
     .x0 = {1.0, 2.0},
     .expected_x = {1.0, 2.0},
     .max_iter = 4,
     .tol = 1e-14,
     .expected_status = SPARSE_OK,
     .expected_iterations = 0,
     .expected_relative_residual = 0.0},
    {.name = "zero-budget",
     .n = 2,
     .dense = {1.0, 0.0, 0.0, 2.0},
     .b = {1.0, 1.0},
     .x0 = {0.0, 0.0},
     .expected_x = {0.0, 0.0},
     .max_iter = 0,
     .tol = 1e-14,
     .expected_status = SPARSE_ERR_NOT_CONVERGED,
     .expected_iterations = 0,
     .expected_relative_residual = 1.0},
    {.name = "one-step-budget",
     .n = 2,
     .dense = {1.0, 0.0, 0.0, 2.0},
     .b = {1.0, 1.0},
     .x0 = {0.0, 0.0},
     .expected_x = {(2.0 / 3.0), (2.0 / 3.0)},
     .max_iter = 1,
     .tol = 1e-14,
     .expected_status = SPARSE_ERR_NOT_CONVERGED,
     .expected_iterations = 1,
     .expected_relative_residual = (1.0 / 3.0)},
    {.name = "diagonal-two-step",
     .n = 2,
     .dense = {1.0, 0.0, 0.0, 2.0},
     .b = {1.0, 1.0},
     .x0 = {0.0, 0.0},
     .expected_x = {1.0, (1.0 / 2.0)},
     .max_iter = 4,
     .tol = 1e-14,
     .expected_status = SPARSE_OK,
     .expected_iterations = 2,
     .expected_relative_residual = 0.0},
    {.name = "tridiagonal-four-step",
     .n = 4,
     .dense = {4.0, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0, 4.0, -1.0, 0.0, 0.0, -1.0,
               4.0},
     .b = {2.0, 4.0, 6.0, 13.0},
     .x0 = {0.0, 0.0, 0.0, 0.0},
     .expected_x = {1.0, 2.0, 3.0, 4.0},
     .max_iter = 6,
     .tol = 1e-13,
     .expected_status = SPARSE_OK,
     .expected_iterations = 4,
     .expected_relative_residual = 0.0},
};

static sparse_err_t s232_frozen_matvec(const void *ctx, idx_t n, const double *x, double *y) {
    const cg_oracle_fixture_t *fixture = ctx;
    if (n != fixture->n)
        return SPARSE_ERR_SHAPE;
    for (idx_t i = 0; i < n; i++) {
        y[i] = 0.0;
        for (idx_t j = 0; j < n; j++)
            y[i] += fixture->dense[(size_t)i * (size_t)n + (size_t)j] * x[j];
    }
    return SPARSE_OK;
}

static void test_s232_frozen_scalar_contract_corpus(void) {
    for (size_t f = 0; f < sizeof(s232_frozen_cases) / sizeof(s232_frozen_cases[0]); f++) {
        const cg_oracle_fixture_t *fixture = &s232_frozen_cases[f];
        SparseMatrix *A = cg_oracle_build_matrix(fixture);
        ASSERT_NOT_NULL(A);
        if (!A)
            return;
        ASSERT_EQ(sparse_rows(A), fixture->n);
        ASSERT_EQ(sparse_cols(A), fixture->n);
        idx_t expected_nnz = 0;
        for (idx_t row = 0; row < fixture->n; row++)
            for (idx_t col = 0; col < fixture->n; col++)
                if (fixture->dense[(size_t)row * (size_t)fixture->n + (size_t)col] != 0.0)
                    expected_nnz++;
        ASSERT_EQ(sparse_nnz(A), expected_nnz);
        for (int route = 0; route < 3; route++) {
            sparse_iter_handle_t handle = {0};
            if (route == 1)
                ASSERT_ERR(sparse_iter_handle_prepare_cg(&handle, fixture->n), SPARSE_OK);
            /* Repeat the prepared-handle path to exercise actual reuse. */
            for (int repeat = 0; repeat < (route == 1 ? 2 : 1); repeat++) {
                double x[CG_ORACLE_MAX_N] = {0};
                double history[CG_ORACLE_MAX_STEPS] = {0};
                for (idx_t i = 0; i < fixture->n; i++)
                    x[i] = fixture->x0[i];
                cg_oracle_trace_t trace = {.progress_phase_matches = 1};
                sparse_iter_opts_t opts = {.max_iter = fixture->max_iter,
                                           .tol = fixture->tol,
                                           .residual_history = history,
                                           .residual_history_len = CG_ORACLE_MAX_STEPS,
                                           .callback = cg_oracle_callback,
                                           .callback_ctx = &trace,
                                           .progress_cb = cg_oracle_progress_callback,
                                           .progress_user = &trace};
                sparse_iter_result_t result = {0};
                sparse_err_t status;
                if (route == 0)
                    status = sparse_solve_cg(A, fixture->b, x, &opts,
                                             cg_oracle_identity_preconditioner, &trace, &result);
                else if (route == 1)
                    status = sparse_solve_cg_with_handle(A, fixture->b, x, &opts,
                                                         cg_oracle_identity_preconditioner, &trace,
                                                         &result, &handle);
                else
                    status = sparse_solve_cg_mf(s232_frozen_matvec, fixture, fixture->n, fixture->b,
                                                x, &opts, cg_oracle_identity_preconditioner, &trace,
                                                &result);
                printf("    s232 %s route=%d repeat=%d iterations=%" SPARSE_PRIDX "\n",
                       fixture->name, route, repeat, result.iterations);
                ASSERT_ERR(status, fixture->expected_status);
                ASSERT_EQ(result.iterations, fixture->expected_iterations);
                ASSERT_EQ(result.converged, fixture->expected_status == SPARSE_OK);
                ASSERT_FALSE(result.breakdown);
                ASSERT_FALSE(result.stagnated);
                ASSERT_EQ(result.residual_history_count, fixture->expected_iterations);
                ASSERT_EQ(trace.callback_calls, fixture->expected_iterations);
                ASSERT_EQ(trace.progress_calls, fixture->expected_iterations);
                ASSERT_EQ(trace.preconditioner_calls, fixture->expected_iterations);
                ASSERT_TRUE(trace.progress_phase_matches);
                double residual = cg_oracle_relative_residual(fixture, x);
                ASSERT_TRUE(isfinite(residual));
                ASSERT_TRUE(isfinite(result.residual_norm));
                ASSERT_NEAR(residual, fixture->expected_relative_residual, 1e-12);
                ASSERT_NEAR(result.residual_norm, residual, 1e-12);
                for (idx_t i = 0; i < fixture->n; i++) {
                    ASSERT_TRUE(isfinite(x[i]));
                    ASSERT_NEAR(x[i], fixture->expected_x[i], 1e-12);
                    for (idx_t j = 0; j < fixture->n; j++)
                        ASSERT_NEAR(sparse_get_phys(A, i, j),
                                    fixture->dense[(size_t)i * (size_t)fixture->n + (size_t)j],
                                    0.0);
                }
                /* Bound oracle reads by the frozen input, even if a broken
                 * solver reports an impossible iteration count. */
                for (idx_t i = 0; i < fixture->expected_iterations; i++) {
                    ASSERT_TRUE(isfinite(history[i]));
                    ASSERT_TRUE(history[i] >= 0.0);
                    ASSERT_EQ(trace.callback_iterations[i], i);
                    ASSERT_EQ(trace.progress_steps[i], i);
                    ASSERT_EQ(trace.progress_totals[i], fixture->max_iter);
                }
            }
            sparse_iter_handle_free(&handle);
        }
        sparse_free(A);
    }
}

static void test_s232_frozen_oracle_nonfinite_control(void) {
    const cg_oracle_fixture_t *fixture = &s232_frozen_cases[1];
    double x[] = {(double)NAN, 2.0};
    ASSERT_FALSE(isfinite(cg_oracle_relative_residual(fixture, x)));
    x[0] = (double)INFINITY;
    ASSERT_FALSE(isfinite(cg_oracle_relative_residual(fixture, x)));
    x[0] = 100.0;
    double corrupted = cg_oracle_relative_residual(fixture, x);
    ASSERT_TRUE(isfinite(corrupted));
    ASSERT_TRUE(corrupted > fixture->tol);
}

#endif
