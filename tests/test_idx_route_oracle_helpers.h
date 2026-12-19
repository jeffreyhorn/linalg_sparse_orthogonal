#ifndef TEST_IDX_ROUTE_ORACLE_HELPERS_H
#define TEST_IDX_ROUTE_ORACLE_HELPERS_H

/* Mathematical fixture data, independent of production conversion/SpMV. */
static const long double s231_A[4][4] = {
    {6, 1, 0, 2},
    {1, 5, -1, 0},
    {0, -1, 4, 1},
    {2, 0, 1, 7},
};
static const double s231_x_expected[4] = {1, -2, 3, -1};
static const double s231_b[4] = {2, -12, 13, -2};

static int s231_solution_accepted(const double x[4], long double *residual_out) {
    long double a_norm = 0, x_norm = 0, b_norm = 0, x_expected_norm = 0;
    long double residual = 0, forward_error = 0;
    for (size_t i = 0; i < 4; i++) {
        if (!isfinite(x[i]) || !isfinite(s231_b[i]) || !isfinite(s231_x_expected[i]))
            return 0;
        x_norm = fmaxl(x_norm, fabsl((long double)x[i]));
        b_norm = fmaxl(b_norm, fabsl((long double)s231_b[i]));
        x_expected_norm = fmaxl(x_expected_norm, fabsl((long double)s231_x_expected[i]));
        forward_error =
            fmaxl(forward_error, fabsl((long double)x[i] - (long double)s231_x_expected[i]));
    }
    for (size_t i = 0; i < 4; i++) {
        long double sum = 0, row_norm = 0;
        for (size_t j = 0; j < 4; j++) {
            if (!isfinite(s231_A[i][j]))
                return 0;
            sum += s231_A[i][j] * (long double)x[j];
            row_norm += fabsl(s231_A[i][j]);
        }
        if (!isfinite(sum) || !isfinite(row_norm))
            return 0;
        a_norm = fmaxl(a_norm, row_norm);
        residual = fmaxl(residual, fabsl(sum - (long double)s231_b[i]));
    }
    long double forward_limit = 1e-12L + 1e-10L * x_expected_norm;
    long double residual_limit = 1e-12L * fmaxl(1, a_norm * x_norm + b_norm);
    if (residual_out)
        *residual_out = residual;
    return isfinite(residual) && isfinite(forward_error) && isfinite(forward_limit) &&
           isfinite(residual_limit) && forward_error <= forward_limit && residual <= residual_limit;
}

static void test_s231_independent_oracle_seed(void) {
    long double residual = 0;
    double x[4];
    memcpy(x, s231_x_expected, sizeof(x));
    ASSERT_TRUE(s231_solution_accepted(x, &residual));
    ASSERT_TRUE(residual == 0);
    /* A tiny rounding perturbation must not become a false near-zero failure. */
    x[0] += 0x1p-48;
    ASSERT_TRUE(s231_solution_accepted(x, &residual));
    x[0] = s231_x_expected[0] + 0.25;
    ASSERT_FALSE(s231_solution_accepted(x, &residual));
    x[0] = (double)NAN;
    ASSERT_FALSE(s231_solution_accepted(x, &residual));
    x[0] = (double)INFINITY;
    ASSERT_FALSE(s231_solution_accepted(x, &residual));

    SparseMatrix *mat = NULL;
    ASSERT_ERR(sparse_load_mm(&mat, DATA_DIR "/s231_spd_sparse_4.mtx"), SPARSE_OK);
    ASSERT_NOT_NULL(mat);
    if (!mat)
        return;
    ASSERT_EQ(sparse_rows(mat), 4);
    ASSERT_EQ(sparse_cols(mat), 4);
    ASSERT_EQ(sparse_nnz(mat), 12);
    for (idx_t i = 0; i < 4; i++) {
        long double expected_rhs = 0;
        long double off_diagonal = 0;
        for (idx_t j = 0; j < 4; j++) {
            ASSERT_NEAR(sparse_get_phys(mat, i, j), s231_A[i][j], 0);
            expected_rhs += s231_A[i][j] * (long double)s231_x_expected[j];
            if (i != j)
                off_diagonal += fabsl(s231_A[i][j]);
        }
        ASSERT_TRUE(expected_rhs == (long double)s231_b[i]);
        ASSERT_TRUE(s231_A[i][i] > off_diagonal);
    }
    sparse_free(mat);
}

#endif
