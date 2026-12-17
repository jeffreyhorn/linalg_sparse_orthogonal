#ifndef TEST_IDX_ROUTE_HELPERS_H
#define TEST_IDX_ROUTE_HELPERS_H

#include "sparse_cholesky.h"
#include "test_idx_route_oracle_helpers.h"

static int s231_csc_matches_fixture(const SparseCsc *csc) {
    static const idx_t pointers[] = {0, 3, 6, 9, 12};
    static const idx_t rows[] = {0, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3};
    static const double values[] = {6, 1, 2, 1, 5, -1, -1, 4, 1, 2, 1, 7};
    if (!csc || csc->rows != 4 || csc->cols != 4 || csc->nnz != 12 || !csc->col_ptr ||
        !csc->row_idx || !csc->values)
        return 0;
    for (size_t i = 0; i < 5; i++)
        if (csc->col_ptr[i] != pointers[i])
            return 0;
    for (size_t i = 0; i < 12; i++)
        if (csc->row_idx[i] != rows[i] || !isfinite(csc->values[i]) || csc->values[i] != values[i])
            return 0;
    return 1;
}

typedef struct {
    size_t typedef_bits, header_bits, archive_bits;
    sparse_err_t load_status, export_status, reconstruct_status, factor_status, solve_status;
    int csc_matches, reconstructed_matches, originals_released, selected_csc;
    int rhs_unchanged, environment_restored;
    double x[4];
} S231RouteProof;

/* The mutation parameters are test controls. The accepted route always uses
 * unmodified CSC data and an explicitly forced CSC backend. */
static void s231_run_connected_route(int perturb_csc, sparse_chol_backend_t backend,
                                     S231RouteProof *proof) {
    memset(proof, 0, sizeof(*proof));
    proof->load_status = proof->export_status = proof->reconstruct_status = proof->factor_status =
        proof->solve_status = SPARSE_ERR_BADARG;
    proof->selected_csc = -1;
    proof->typedef_bits = sizeof(idx_t) * CHAR_BIT;
    proof->header_bits = SPARSE_BUILT_IDX_BITS;
    proof->archive_bits = sparse_idx_bits();
    for (size_t i = 0; i < 4; i++)
        proof->x[i] = -99;
    if (proof->typedef_bits != SPARSE_IDX_BITS || proof->header_bits != SPARSE_IDX_BITS ||
        proof->archive_bits != SPARSE_IDX_BITS)
        return; /* Preflight must precede every index-bearing call. */

    const char *old_backend = getenv("SPARSE_CHOL_DENSE_BACKEND");
    char *saved_backend = NULL;
    if (old_backend) {
        size_t length = strlen(old_backend) + 1;
        saved_backend = malloc(length);
        if (!saved_backend)
            return;
        memcpy(saved_backend, old_backend, length);
    }
    SparseMatrix *loaded = NULL, *working = NULL;
    SparseCsc *csc = NULL;
    if (tf_setenv("SPARSE_CHOL_DENSE_BACKEND", "builtin") != 0)
        goto cleanup;
    proof->load_status = sparse_load_mm(&loaded, DATA_DIR "/s231_spd_sparse_4.mtx");
    if (proof->load_status != SPARSE_OK || !loaded)
        goto cleanup;
    proof->export_status = sparse_to_csc(loaded, &csc);
    if (proof->export_status != SPARSE_OK || !s231_csc_matches_fixture(csc))
        goto cleanup;
    if (perturb_csc)
        csc->values[0] += 1; /* Keep SPD while changing the system being solved. */
    proof->csc_matches = s231_csc_matches_fixture(csc);
    proof->reconstruct_status = sparse_from_csc(csc, &working);
    if (proof->reconstruct_status != SPARSE_OK || !working)
        goto cleanup;
    proof->reconstructed_matches =
        sparse_rows(working) == 4 && sparse_cols(working) == 4 && sparse_nnz(working) == 12;
    for (idx_t i = 0; i < 4; i++)
        for (idx_t j = 0; j < 4; j++)
            if ((long double)sparse_get_phys(working, i, j) != s231_A[i][j])
                proof->reconstructed_matches = 0;
    if (!perturb_csc && !proof->reconstructed_matches)
        goto cleanup;

    sparse_free(loaded);
    loaded = NULL;
    sparse_csc_free(csc);
    csc = NULL;
    proof->originals_released = 1;

    /* Reconstructed public CSC input is still unfactored. Do not interpret
     * the hard-error solution buffer as numerical output. */
    ASSERT_ERR(sparse_cholesky_solve(working, s231_b, proof->x), SPARSE_ERR_BADARG);

    sparse_cholesky_opts_t opts = {0};
    opts.reorder = SPARSE_REORDER_NONE;
    opts.backend = backend;
    opts.used_csc_path = &proof->selected_csc;
    proof->factor_status = sparse_cholesky_factor_opts(working, &opts);
    if (proof->factor_status != SPARSE_OK)
        goto cleanup;
    double rhs[4];
    memcpy(rhs, s231_b, sizeof(rhs));
    proof->solve_status = sparse_cholesky_solve(working, rhs, proof->x);
    proof->rhs_unchanged = memcmp(rhs, s231_b, sizeof(rhs)) == 0;

cleanup:
    sparse_free(loaded);
    sparse_csc_free(csc);
    sparse_free(working);
    proof->environment_restored = saved_backend
                                      ? tf_setenv("SPARSE_CHOL_DENSE_BACKEND", saved_backend) == 0
                                      : tf_unsetenv("SPARSE_CHOL_DENSE_BACKEND") == 0;
    free(saved_backend);
}

static int s231_route_proof_accepted(const S231RouteProof *proof) {
    return proof->typedef_bits == SPARSE_IDX_BITS && proof->header_bits == SPARSE_IDX_BITS &&
           proof->archive_bits == SPARSE_IDX_BITS && proof->load_status == SPARSE_OK &&
           proof->export_status == SPARSE_OK && proof->reconstruct_status == SPARSE_OK &&
           proof->factor_status == SPARSE_OK && proof->solve_status == SPARSE_OK &&
           proof->csc_matches && proof->reconstructed_matches && proof->originals_released &&
           proof->selected_csc == 1 && proof->rhs_unchanged && proof->environment_restored &&
           s231_solution_accepted(proof->x, NULL);
}

static void test_s231_connected_csc_cholesky_route(void) {
    S231RouteProof proof;
    s231_run_connected_route(0, SPARSE_CHOL_BACKEND_CSC, &proof);
    ASSERT_EQ(proof.typedef_bits, SPARSE_IDX_BITS);
    ASSERT_EQ(proof.header_bits, SPARSE_IDX_BITS);
    ASSERT_EQ(proof.archive_bits, SPARSE_IDX_BITS);
    ASSERT_ERR(proof.load_status, SPARSE_OK);
    ASSERT_ERR(proof.export_status, SPARSE_OK);
    ASSERT_ERR(proof.reconstruct_status, SPARSE_OK);
    ASSERT_ERR(proof.factor_status, SPARSE_OK);
    ASSERT_ERR(proof.solve_status, SPARSE_OK);
    ASSERT_EQ(proof.selected_csc, 1);
    ASSERT_TRUE(proof.csc_matches);
    ASSERT_TRUE(proof.reconstructed_matches);
    ASSERT_TRUE(proof.originals_released);
    ASSERT_TRUE(proof.rhs_unchanged);
    ASSERT_TRUE(proof.environment_restored);
    ASSERT_TRUE(s231_route_proof_accepted(&proof));
    long double residual = (long double)NAN;
    ASSERT_TRUE(s231_solution_accepted(proof.x, &residual));
    ASSERT_TRUE(isfinite(residual));
    printf("    s231 route: typedef=%zu header=%zu archive=%zu csc=%d x=[%.17g,%.17g,%.17g,%.17g] "
           "residual=%.5Le\n",
           proof.typedef_bits, proof.header_bits, proof.archive_bits, proof.selected_csc,
           proof.x[0], proof.x[1], proof.x[2], proof.x[3], residual);
}

static void test_s231_route_rejects_bypass_and_corruption(void) {
    S231RouteProof proof;
    s231_run_connected_route(1, SPARSE_CHOL_BACKEND_CSC, &proof);
    ASSERT_ERR(proof.reconstruct_status, SPARSE_OK);
    ASSERT_ERR(proof.factor_status, SPARSE_OK);
    ASSERT_ERR(proof.solve_status, SPARSE_OK);
    ASSERT_TRUE(proof.originals_released);
    ASSERT_FALSE(proof.csc_matches);
    ASSERT_FALSE(proof.reconstructed_matches);
    ASSERT_FALSE(s231_solution_accepted(proof.x, NULL));
    ASSERT_FALSE(s231_route_proof_accepted(&proof));

    s231_run_connected_route(0, SPARSE_CHOL_BACKEND_LINKED_LIST, &proof);
    ASSERT_ERR(proof.factor_status, SPARSE_OK);
    ASSERT_ERR(proof.solve_status, SPARSE_OK);
    ASSERT_TRUE(s231_solution_accepted(proof.x, NULL));
    ASSERT_EQ(proof.selected_csc, 0);
    ASSERT_FALSE(s231_route_proof_accepted(&proof));

    s231_run_connected_route(0, SPARSE_CHOL_BACKEND_CSC, &proof);
    ASSERT_TRUE(s231_route_proof_accepted(&proof));
    S231RouteProof changed = proof;
    changed.archive_bits = SPARSE_IDX_BITS == 32 ? 64 : 32;
    ASSERT_FALSE(s231_route_proof_accepted(&changed));
    changed = proof;
    changed.factor_status = SPARSE_ERR_ALLOC;
    ASSERT_FALSE(s231_route_proof_accepted(&changed));
    changed = proof;
    changed.originals_released = 0;
    ASSERT_FALSE(s231_route_proof_accepted(&changed));
    changed = proof;
    changed.x[0] = (double)NAN;
    ASSERT_FALSE(s231_route_proof_accepted(&changed));
    memset(&changed, 0, sizeof(changed));
    ASSERT_FALSE(s231_route_proof_accepted(&changed));
}

#endif
