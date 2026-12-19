#ifndef TEST_IDX_ROUTE_CORPUS_HELPERS_H
#define TEST_IDX_ROUTE_CORPUS_HELPERS_H

#include "sparse_cholesky.h"
#include "test_idx_route_oracle_helpers.h"
#include <inttypes.h>

#define S231_CORPUS_MAX_N 100

static const char *const s231_case_ids[] = {
    "sparse-general",
    "symmetric-lower",
    "symmetric-upper",
    "integer-general",
    "pattern-diagonal",
    "diagonal-8",
    "dense-4",
    "banded-64",
    "permuted",
    "duplicate",
    "final-zero",
    "zero-rhs",
    "nos4",
    "indefinite",
    "zero",
    "nonsymmetric",
    "rectangular",
};
static const char *const s231_case_paths[] = {
    DATA_DIR "/s231_spd_sparse_4.mtx",
    DATA_DIR "/s231_route/symmetric-lower.mtx",
    DATA_DIR "/s231_route/symmetric-upper.mtx",
    DATA_DIR "/s231_route/integer-general.mtx",
    DATA_DIR "/s231_route/pattern-diagonal.mtx",
    DATA_DIR "/s231_route/diagonal-8.mtx",
    DATA_DIR "/s231_route/dense-4.mtx",
    DATA_DIR "/s231_route/banded-64.mtx",
    DATA_DIR "/s231_route/permuted.mtx",
    DATA_DIR "/s231_route/duplicate.mtx",
    DATA_DIR "/s231_route/final-zero.mtx",
    DATA_DIR "/s231_route/zero-rhs.mtx",
    DATA_DIR "/suitesparse/nos4.mtx",
    DATA_DIR "/s231_route/indefinite.mtx",
    DATA_DIR "/s231_route/zero.mtx",
    DATA_DIR "/s231_route/nonsymmetric.mtx",
    DATA_DIR "/s231_route/rectangular.mtx",
};

typedef struct {
    size_t rows, cols, nnz;
    double a[S231_CORPUS_MAX_N][S231_CORPUS_MAX_N];
    double expected_x[S231_CORPUS_MAX_N], b[S231_CORPUS_MAX_N];
} S231CorpusFixture;

typedef struct {
    long double residual, backward, forward, forward_limit;
} S231CorpusMetrics;

/* Deliberately independent, bounded reader for the frozen nos4 reference,
 * not a second general Matrix Market implementation. Never calls sparse_load_mm. */
static int s231_read_nos4_reference(S231CorpusFixture *fixture) {
    FILE *fp = fopen(DATA_DIR "/suitesparse/nos4.mtx", "r");
    if (!fp)
        return 0;
    char line[256];
    int ok = 0;
    if (!fgets(line, sizeof(line), fp))
        goto done;
    line[strcspn(line, "\r\n")] = '\0';
    if (strcmp(line, "%%MatrixMarket matrix coordinate real symmetric") != 0)
        goto done;
    do {
        if (!fgets(line, sizeof(line), fp))
            goto done;
    } while (line[0] == '%');
    size_t rows = 0, cols = 0, records = 0;
    if (sscanf(line, "%zu %zu %zu", &rows, &cols, &records) != 3 || rows != 100 || cols != 100 ||
        records != 347)
        goto done;
    fixture->rows = rows;
    fixture->cols = cols;
    for (size_t k = 0; k < records; k++) {
        unsigned i = 0, j = 0;
        double value = 0;
        if (fscanf(fp, "%u %u %lf", &i, &j, &value) != 3 || i < 1 || i > 100 || j < 1 || j > i ||
            !isfinite(value) || value == 0 || fixture->a[i - 1][j - 1] != 0)
            goto done;
        fixture->a[i - 1][j - 1] = value;
        fixture->a[j - 1][i - 1] = value;
    }
    ok = !ferror(fp);
done:
    if (fclose(fp) != 0)
        ok = 0;
    return ok;
}

static int s231_prepare_corpus_fixture(size_t which, S231CorpusFixture *fixture) {
    memset(fixture, 0, sizeof(*fixture));
    fixture->rows = fixture->cols = 4;
    if (which <= 3 || (which >= 8 && which <= 11)) {
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 4; j++)
                fixture->a[i][j] = (double)s231_A[i][j];
    } else if (which == 4) {
        for (size_t i = 0; i < 4; i++)
            fixture->a[i][i] = 1;
    } else if (which == 5 || which == 7) {
        fixture->rows = fixture->cols = which == 5 ? 8 : 64;
        for (size_t i = 0; i < fixture->rows; i++) {
            fixture->a[i][i] = which == 5 ? (double)(i + 2) : 4;
            if (which == 7 && i > 0)
                fixture->a[i][i - 1] = fixture->a[i - 1][i] = -1;
        }
    } else if (which == 6) {
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 4; j++)
                fixture->a[i][j] = i == j ? (double)(i + 5) : 1;
    } else if (which == 12) {
        if (!s231_read_nos4_reference(fixture))
            return 0;
    } else {
        fixture->rows = fixture->cols = 2;
        if (which == 13) {
            fixture->a[0][0] = 1;
            fixture->a[1][1] = -1;
        } else if (which == 15) {
            fixture->a[0][0] = fixture->a[1][1] = 2;
            fixture->a[0][1] = 1;
        } else if (which == 16) {
            fixture->cols = 3;
            fixture->a[0][0] = 1;
        } else if (which != 14) {
            return 0;
        }
    }
    static const size_t permutation[] = {2, 0, 3, 1};
    if (which == 8)
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 4; j++)
                fixture->a[i][j] = (double)s231_A[permutation[i]][permutation[j]];
    for (size_t i = 0; i < fixture->rows; i++) {
        fixture->expected_x[i] = fixture->rows == 4 ? s231_x_expected[i] : (double)(i + 1);
        if (which == 8)
            fixture->expected_x[i] = s231_x_expected[permutation[i]];
        if (which == 11)
            fixture->expected_x[i] = 0;
        for (size_t j = 0; j < fixture->cols; j++)
            fixture->nnz += fixture->a[i][j] != 0;
    }
    for (size_t i = 0; i < fixture->rows; i++) {
        long double sum = 0;
        for (size_t j = 0; j < fixture->cols; j++)
            sum += (long double)fixture->a[i][j] * (long double)fixture->expected_x[j];
        fixture->b[i] = (double)sum;
        if (!isfinite(fixture->b[i]))
            return 0;
    }
    return which != 12 || fixture->nnz == 594;
}

static int s231_corpus_csc_matches(const SparseCsc *csc, const S231CorpusFixture *fixture) {
    if (!csc || csc->rows != (idx_t)fixture->rows || csc->cols != (idx_t)fixture->cols ||
        csc->nnz != (idx_t)fixture->nnz || !csc->col_ptr || !csc->row_idx || !csc->values)
        return 0;
    size_t pos = 0;
    for (size_t j = 0; j < fixture->cols; j++) {
        if (csc->col_ptr[j] != (idx_t)pos)
            return 0;
        for (size_t i = 0; i < fixture->rows; i++) {
            if (fixture->a[i][j] == 0)
                continue;
            if (pos >= fixture->nnz || csc->row_idx[pos] != (idx_t)i ||
                !isfinite(csc->values[pos]) || csc->values[pos] != fixture->a[i][j])
                return 0;
            pos++;
        }
    }
    return pos == fixture->nnz && csc->col_ptr[fixture->cols] == (idx_t)pos;
}

static uint64_t s231_digest_word(uint64_t hash, uint64_t word) {
    for (unsigned byte = 0; byte < 8; byte++) {
        hash ^= (word >> (8 * byte)) & 255;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

/* Width-independent canonical words, not raw idx_t memory. A comparison
 * signature, not a cryptographic provenance digest. */
static uint64_t s231_corpus_csc_digest(const SparseCsc *csc) {
    _Static_assert(sizeof(double) == sizeof(uint64_t), "corpus signature requires 64-bit double");
    uint64_t hash = UINT64_C(14695981039346656037);
    hash = s231_digest_word(hash, (uint64_t)csc->rows);
    hash = s231_digest_word(hash, (uint64_t)csc->cols);
    hash = s231_digest_word(hash, (uint64_t)csc->nnz);
    for (idx_t j = 0; j < csc->cols; j++)
        hash = s231_digest_word(hash, (uint64_t)csc->col_ptr[j]);
    hash = s231_digest_word(hash, (uint64_t)csc->col_ptr[csc->cols]);
    for (idx_t k = 0; k < csc->nnz; k++) {
        uint64_t bits = 0;
        memcpy(&bits, &csc->values[k], sizeof(bits));
        hash = s231_digest_word(hash, (uint64_t)csc->row_idx[k]);
        hash = s231_digest_word(hash, bits);
    }
    return hash;
}

static int s231_corpus_metrics_accepted(const S231CorpusMetrics *metrics) {
    return isfinite(metrics->residual) && metrics->residual >= 0 && isfinite(metrics->backward) &&
           metrics->backward >= 0 && metrics->backward <= 1e-12L && isfinite(metrics->forward) &&
           metrics->forward >= 0 && isfinite(metrics->forward_limit) &&
           metrics->forward_limit > 0 && metrics->forward <= metrics->forward_limit;
}

static int s231_corpus_evaluate(const S231CorpusFixture *fixture, const double *x,
                                S231CorpusMetrics *metrics) {
    memset(metrics, 0, sizeof(*metrics));
    long double a_norm = 0, x_norm = 0, b_norm = 0, expected_norm = 0;
    for (size_t i = 0; i < fixture->rows; i++) {
        if (!isfinite(x[i]) || !isfinite(fixture->b[i]) || !isfinite(fixture->expected_x[i]))
            return 0;
        x_norm = fmaxl(x_norm, fabsl((long double)x[i]));
        b_norm = fmaxl(b_norm, fabsl((long double)fixture->b[i]));
        expected_norm = fmaxl(expected_norm, fabsl((long double)fixture->expected_x[i]));
        metrics->forward =
            fmaxl(metrics->forward, fabsl((long double)x[i] - (long double)fixture->expected_x[i]));
    }
    for (size_t i = 0; i < fixture->rows; i++) {
        long double sum = 0, row_norm = 0;
        for (size_t j = 0; j < fixture->cols; j++) {
            if (!isfinite(fixture->a[i][j]))
                return 0;
            sum += (long double)fixture->a[i][j] * (long double)x[j];
            row_norm += fabsl((long double)fixture->a[i][j]);
        }
        if (!isfinite(sum) || !isfinite(row_norm))
            return 0;
        a_norm = fmaxl(a_norm, row_norm);
        metrics->residual = fmaxl(metrics->residual, fabsl(sum - (long double)fixture->b[i]));
    }
    long double scale = fmaxl(1, a_norm * x_norm + b_norm);
    if (!isfinite(scale))
        return 0;
    metrics->backward = metrics->residual / scale;
    metrics->forward_limit = 1e-12L + 1e-10L * expected_norm;
    return s231_corpus_metrics_accepted(metrics);
}

static void s231_run_corpus_case(size_t which) {
    ASSERT_EQ(sizeof(idx_t) * CHAR_BIT, SPARSE_IDX_BITS);
    ASSERT_EQ(SPARSE_BUILT_IDX_BITS, SPARSE_IDX_BITS);
    ASSERT_EQ(sparse_idx_bits(), SPARSE_IDX_BITS);
    if (sizeof(idx_t) * CHAR_BIT != SPARSE_IDX_BITS || SPARSE_BUILT_IDX_BITS != SPARSE_IDX_BITS ||
        sparse_idx_bits() != SPARSE_IDX_BITS)
        return;
    S231CorpusFixture *fixture = calloc(1, sizeof(*fixture));
    ASSERT_NOT_NULL(fixture);
    if (!fixture)
        return;
    int prepared = s231_prepare_corpus_fixture(which, fixture);
    ASSERT_TRUE(prepared);
    if (!prepared) {
        free(fixture);
        return;
    }
    const char *old = getenv("SPARSE_CHOL_DENSE_BACKEND");
    char *saved = NULL;
    if (old) {
        saved = malloc(strlen(old) + 1);
        ASSERT_NOT_NULL(saved);
        if (!saved) {
            free(fixture);
            return;
        }
        strcpy(saved, old);
    }
    SparseMatrix *loaded = NULL, *working = NULL;
    SparseCsc *csc = NULL;
    int load = -1, export = -1, reconstruct = -1, factor = -1, solve = -1, selected = -1;
    uint64_t digest = 0;
    double x[S231_CORPUS_MAX_N], rhs[S231_CORPUS_MAX_N];
    for (size_t i = 0; i < S231_CORPUS_MAX_N; i++)
        x[i] = -99;
    S231CorpusMetrics metrics = {0};
    int env_status = tf_setenv("SPARSE_CHOL_DENSE_BACKEND", "builtin");
    ASSERT_EQ(env_status, 0);
    if (env_status != 0)
        goto cleanup;
    load = (int)sparse_load_mm(&loaded, s231_case_paths[which]);
    ASSERT_EQ(load, SPARSE_OK);
    if (load != SPARSE_OK || !loaded)
        goto cleanup;
    export = (int)sparse_to_csc(loaded, &csc);
    ASSERT_EQ(export, SPARSE_OK);
    int matches = export == SPARSE_OK && s231_corpus_csc_matches(csc, fixture);
    ASSERT_TRUE(matches);
    if (!matches)
        goto cleanup;
    digest = s231_corpus_csc_digest(csc);
    reconstruct = (int)sparse_from_csc(csc, &working);
    ASSERT_EQ(reconstruct, SPARSE_OK);
    if (reconstruct != SPARSE_OK || !working)
        goto cleanup;
    int reconstructed_matches = sparse_rows(working) == (idx_t)fixture->rows &&
                                sparse_cols(working) == (idx_t)fixture->cols &&
                                sparse_nnz(working) == (idx_t)fixture->nnz;
    ASSERT_TRUE(reconstructed_matches);
    if (!reconstructed_matches)
        goto cleanup;
    for (size_t i = 0; i < fixture->rows; i++)
        for (size_t j = 0; j < fixture->cols; j++) {
            double actual = sparse_get_phys(working, (idx_t)i, (idx_t)j);
            ASSERT_NEAR(actual, fixture->a[i][j], 0);
            if (!isfinite(actual) || actual != fixture->a[i][j])
                reconstructed_matches = 0;
        }
    if (!reconstructed_matches)
        goto cleanup;
    sparse_free(loaded);
    loaded = NULL;
    sparse_csc_free(csc);
    csc = NULL;
    sparse_cholesky_opts_t opts = {0};
    opts.backend = SPARSE_CHOL_BACKEND_CSC;
    opts.reorder = SPARSE_REORDER_NONE;
    opts.used_csc_path = &selected;
    factor = (int)sparse_cholesky_factor_opts(working, &opts);
    ASSERT_EQ(factor, which < 13 ? SPARSE_OK : which == 16 ? SPARSE_ERR_SHAPE : SPARSE_ERR_NOT_SPD);
    if (which >= 13 || factor != SPARSE_OK)
        goto cleanup;
    ASSERT_EQ(selected, 1);
    memcpy(rhs, fixture->b, sizeof(rhs));
    solve = (int)sparse_cholesky_solve(working, rhs, x);
    ASSERT_EQ(solve, SPARSE_OK);
    ASSERT_TRUE(memcmp(rhs, fixture->b, sizeof(rhs)) == 0);
    if (solve == SPARSE_OK)
        ASSERT_TRUE(s231_corpus_evaluate(fixture, x, &metrics));
cleanup:
    if (which >= 13)
        ASSERT_EQ(solve, -1);
    printf("S231_CASE\t%s\t%d\t%zu\t%zu\t%zu\t%016" PRIx64 "\t%d\t%d\t%d\t%d\t%d\t%d\t",
           s231_case_ids[which], SPARSE_IDX_BITS, fixture->rows, fixture->cols, fixture->nnz,
           digest, load, export, reconstruct, factor, solve, selected);
    if (which < 13 && solve == SPARSE_OK) {
        printf("%.17Le\t%.17Le\t%.17Le\t", metrics.residual, metrics.backward, metrics.forward);
        for (size_t i = 0; i < fixture->rows; i++)
            printf("%s%.17g", i ? "," : "", x[i]);
    } else {
        printf("NA\tNA\tNA\tNA");
    }
    printf("\n");
    sparse_free(loaded);
    sparse_csc_free(csc);
    sparse_free(working);
    int restored = saved ? tf_setenv("SPARSE_CHOL_DENSE_BACKEND", saved)
                         : tf_unsetenv("SPARSE_CHOL_DENSE_BACKEND");
    ASSERT_EQ(restored, 0);
    free(saved);
    free(fixture);
}

static void test_s231_route_positive_corpus(void) {
    for (size_t which = 0; which < 13; which++)
        s231_run_corpus_case(which);
}

static void test_s231_route_non_spd_and_shape_corpus(void) {
    for (size_t which = 13; which < 17; which++)
        s231_run_corpus_case(which);
}

static void test_s231_corpus_oracle_corruption(void) {
    S231CorpusFixture *fixture = calloc(1, sizeof(*fixture));
    ASSERT_NOT_NULL(fixture);
    if (!fixture)
        return;
    ASSERT_TRUE(s231_prepare_corpus_fixture(0, fixture));
    S231CorpusMetrics metrics;
    double x[4] = {1, -2, 3, -1};
    ASSERT_TRUE(s231_corpus_evaluate(fixture, x, &metrics));
    metrics.residual = (long double)NAN;
    ASSERT_FALSE(s231_corpus_metrics_accepted(&metrics));
    ASSERT_TRUE(s231_corpus_evaluate(fixture, x, &metrics));
    metrics.backward = (long double)INFINITY;
    ASSERT_FALSE(s231_corpus_metrics_accepted(&metrics));
    x[0] += 0.25;
    ASSERT_FALSE(s231_corpus_evaluate(fixture, x, &metrics));
    x[0] = (double)NAN;
    ASSERT_FALSE(s231_corpus_evaluate(fixture, x, &metrics));
    idx_t pointers[] = {0, 3, 6, 9, 12};
    idx_t rows[] = {0, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3};
    double values[] = {6, 1, 2, 1, 5, -1, -1, 4, 1, 2, 1, 7};
    SparseCsc csc = {
        .rows = 4, .cols = 4, .nnz = 12, .col_ptr = pointers, .row_idx = rows, .values = values};
    ASSERT_TRUE(s231_corpus_csc_matches(&csc, fixture));
    idx_t bad_pointers[] = {0, 3, 6, 9, 11};
    SparseCsc bad_pointer = csc;
    bad_pointer.col_ptr = bad_pointers;
    ASSERT_FALSE(s231_corpus_csc_matches(&bad_pointer, fixture));
    idx_t bad_rows[] = {1, 1, 3, 0, 1, 2, 1, 2, 3, 0, 2, 3};
    SparseCsc bad_row = csc;
    bad_row.row_idx = bad_rows;
    ASSERT_FALSE(s231_corpus_csc_matches(&bad_row, fixture));
    double bad_values[] = {(double)NAN, 1, 2, 1, 5, -1, -1, 4, 1, 2, 1, 7};
    SparseCsc bad_value = csc;
    bad_value.values = bad_values;
    ASSERT_FALSE(s231_corpus_csc_matches(&bad_value, fixture));
    free(fixture);
}

#endif
