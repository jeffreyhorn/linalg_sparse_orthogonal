#ifndef TEST_MM_METADATA_HELPERS_H
#define TEST_MM_METADATA_HELPERS_H

#include "sparse_alloc_internal.h"
#include "sparse_matrix_internal.h"
#include <stdint.h>

/* All metadata files are bounded. Injection blocks the first checked
 * allocation for enormous but representable dimensions/counts. */
static void s231_check_mm_bytes(const char *name, const char *text, size_t text_length,
                                sparse_err_t expected, int inject, int expect_hook_consumed) {
    const char *path = tf_tmp("s231_metadata.mtx");
    ASSERT_TRUE(text_length <= 4096);
    if (text_length > 4096)
        return;
    FILE *fp = fopen(path, "wb");
    ASSERT_NOT_NULL(fp);
    if (!fp)
        return;
    size_t written = fwrite(text, 1, text_length, fp);
    int closed = fclose(fp);
    ASSERT_TRUE(written == text_length);
    ASSERT_EQ(closed, 0);
    if (written != text_length || closed != 0)
        return;

    /* A real pre-existing object tests that the API clears its output. */
    SparseMatrix *sentinel = sparse_create(1, 1);
    ASSERT_NOT_NULL(sentinel);
    if (!sentinel)
        return;
    SparseMatrix *out = sentinel;
    if (inject)
        sparse_alloc_test_fail_after(0);
    sparse_err_t actual = sparse_load_mm(&out, path);
    void *probe = NULL;
    int consumed = -1;
    if (inject) {
        /* The hook resets after firing. A successful one-byte probe means
         * the loader already consumed it; a failure means it remained armed. */
        consumed = sparse_malloc_array(1, 1, &probe) == SPARSE_OK;
        free(probe);
    }
    sparse_alloc_test_reset();
    printf("    s231 %s: bits=%d status=%d expected=%d hook=%d\n", name, SPARSE_IDX_BITS,
           (int)actual, (int)expected, consumed);
    ASSERT_ERR(actual, expected);
    ASSERT_NULL(out);
    if (inject)
        ASSERT_EQ(consumed, expect_hook_consumed);
    if (out != sentinel)
        sparse_free(out);
    sparse_free(sentinel);
    ASSERT_EQ(remove(path), 0);

    /* Valid retry checks cleanup and that failure injection cannot leak. */
    fp = fopen(path, "w");
    ASSERT_NOT_NULL(fp);
    if (!fp)
        return;
    int wrote =
        fputs("%%MatrixMarket matrix coordinate real general\n+01 +01 +01\n+01 +01 2\n", fp);
    closed = fclose(fp);
    ASSERT_TRUE(wrote >= 0);
    ASSERT_EQ(closed, 0);
    out = NULL;
    ASSERT_ERR(sparse_load_mm(&out, path), SPARSE_OK);
    ASSERT_NOT_NULL(out);
    if (out) {
        ASSERT_EQ(sparse_rows(out), 1);
        ASSERT_EQ(sparse_nnz(out), 1);
        ASSERT_NEAR(sparse_get_phys(out, 0, 0), 2.0, 0.0);
    }
    sparse_free(out);
    ASSERT_EQ(remove(path), 0);
}

static void s231_check_mm(const char *name, const char *text, sparse_err_t expected, int inject,
                          int expect_hook_consumed) {
    s231_check_mm_bytes(name, text, strlen(text), expected, inject, expect_hook_consumed);
}

static void test_s231_mm_malformed_metadata(void) {
    static const char *const bodies[] = {
        "x 1 0\n",        "1 x 0\n",        "1 1 x\n",        "1 1\n",           "-1 1 0\n",
        "1 -1 0\n",       "1 1 -1\n",       "0 1 0\n",        "1 0 0\n",         "1 1 1\n",
        "1 1 1\n1 1\n",   "1 1 1\n0 1 2\n", "1 1 1\n1 0 2\n", "1 1 1\n-1 1 2\n", "1 1 1\n1 -1 2\n",
        "1 1 1\n2 1 2\n", "1 1 1\n1 2 2\n", "1z 1 0\n",       "1 1 1\n1z 1 2\n", "1 1 1\n ",
        "1 1 1\n+",       "1 1 1\n1",       "1 1 1\n1 ",      "1 1 1\n1 +",      "1 1 1\n1 1 ",
    };
    for (size_t i = 0; i < sizeof(bodies) / sizeof(bodies[0]); i++) {
        char text[256];
        int length = snprintf(text, sizeof(text),
                              "%%%%MatrixMarket matrix coordinate real general\n%s", bodies[i]);
        ASSERT_TRUE(length > 0 && (size_t)length < sizeof(text));
        s231_check_mm(bodies[i], text, SPARSE_ERR_PARSE, 0, 0);
    }
    s231_check_mm("rectangular-symmetric",
                  "%%MatrixMarket matrix coordinate real symmetric\n2 3 0\n", SPARSE_ERR_PARSE, 0,
                  0);
    s231_check_mm("header-only", "%%MatrixMarket matrix coordinate real general\n",
                  SPARSE_ERR_PARSE, 0, 0);
    s231_check_mm("comments-without-dimensions",
                  "%%MatrixMarket matrix coordinate real general\n% comment\n", SPARSE_ERR_PARSE, 0,
                  0);
    static const char nul_metadata[] =
        "%%MatrixMarket matrix coordinate real general\n1 1 1\0junk\n1 1 2\n";
    s231_check_mm_bytes("embedded-NUL-metadata", nul_metadata, sizeof(nul_metadata) - 1,
                        SPARSE_ERR_PARSE, 0, 0);
    char long_metadata[1200];
    static const char metadata_prefix[] = "%%MatrixMarket matrix coordinate real general\n1 1 ";
    memcpy(long_metadata, metadata_prefix, sizeof(metadata_prefix) - 1);
    memset(long_metadata + sizeof(metadata_prefix) - 1, '0', 1019);
    static const char overflow_suffix[] = "9223372036854775808\n";
    memcpy(long_metadata + sizeof(metadata_prefix) - 1 + 1019, overflow_suffix,
           sizeof(overflow_suffix));
    s231_check_mm("truncated-metadata-count", long_metadata, SPARSE_ERR_PARSE, 0, 0);
    char long_coordinate[130];
    memset(long_coordinate, '0', 128);
    long_coordinate[128] = '1';
    long_coordinate[129] = '\0';
    char text[512];
    int length = snprintf(text, sizeof(text),
                          "%%%%MatrixMarket matrix coordinate real general\n1 1 1\n%s 1 2\n",
                          long_coordinate);
    ASSERT_TRUE(length > 0 && (size_t)length < sizeof(text));
    s231_check_mm("overlong-coordinate-token", text, SPARSE_ERR_PARSE, 0, 0);

    /* fwrite with explicit lengths preserves NUL and its hidden suffix. */
    static const struct {
        const char *record;
        size_t length;
    } nul_records[] = {
        {"1\0junk 1 2\n", sizeof("1\0junk 1 2\n") - 1},
        {"1 1\0junk 2\n", sizeof("1 1\0junk 2\n") - 1},
        {"1\0 1 2\n", sizeof("1\0 1 2\n") - 1},
        {"1 1\0 2\n", sizeof("1 1\0 2\n") - 1},
        {"\0junk 1 2\n", sizeof("\0junk 1 2\n") - 1},
        {"1 \0junk 2\n", sizeof("1 \0junk 2\n") - 1},
    };
    static const char prefix[] = "%%MatrixMarket matrix coordinate real general\n1 1 1\n";
    for (size_t i = 0; i < sizeof(nul_records) / sizeof(nul_records[0]); i++) {
        size_t byte_length = sizeof(prefix) - 1 + nul_records[i].length;
        ASSERT_TRUE(byte_length <= sizeof(text));
        if (byte_length > sizeof(text))
            return;
        memcpy(text, prefix, sizeof(prefix) - 1);
        memcpy(text + sizeof(prefix) - 1, nul_records[i].record, nul_records[i].length);
        s231_check_mm_bytes("embedded-NUL-coordinate", text, byte_length, SPARSE_ERR_PARSE, 0, 0);
    }
}

static void test_s231_mm_index_text_boundaries(void) {
    const char *tokens[] = {
        "2147483647",
        "2147483648",
        "9223372036854775807",
        "9223372036854775808",
        ("99999999999999999999999999999999999999999999999999"
         "99999999999999999999999999999999999999999999999999"),
    };
    const uintmax_t magnitudes[] = {INT32_MAX, UINT64_C(2147483648), INT64_MAX};
    for (size_t i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
        int fits = i == 0 || (SPARSE_IDX_BITS == 64 && i <= 2);
        for (int field = 0; field < 3; field++) {
            char text[512];
            /* Count zero avoids triplets for dimension cases. Huge counts
             * hit either checked byte overflow or the armed allocation. */
            int length = snprintf(text, sizeof(text),
                                  "%%%%MatrixMarket matrix coordinate real general\n%s %s %s\n",
                                  field == 0 ? tokens[i] : "1", field == 1 ? tokens[i] : "1",
                                  field == 2 ? tokens[i] : "0");
            ASSERT_TRUE(length > 0 && (size_t)length < sizeof(text));
            int hook = fits;
            if (fits && field != 1) {
                size_t bytes = 0;
                hook = !sparse_idx_count_bytes_overflow(
                    (idx_t)magnitudes[i], field == 0 ? sizeof(Node *) : sizeof(SparseBuildEntry),
                    &bytes);
            }
            s231_check_mm(tokens[i], text, fits ? SPARSE_ERR_ALLOC : SPARSE_ERR_PARSE, 1, hook);
        }
        /* Coordinate cases allocate only one triplet and a 1x1 matrix. */
        for (int field = 0; field < 2; field++) {
            char text[512];
            int length =
                snprintf(text, sizeof(text),
                         "%%%%MatrixMarket matrix coordinate real general\n1 1 1\n%s %s 2\n",
                         field == 0 ? tokens[i] : "1", field == 1 ? tokens[i] : "1");
            ASSERT_TRUE(length > 0 && (size_t)length < sizeof(text));
            s231_check_mm(tokens[i], text, SPARSE_ERR_PARSE, 0, 0);
        }
    }
}

static void test_s231_mm_size_arithmetic(void) {
    size_t result = 0;
    ASSERT_TRUE(sparse_size_add_overflow(SIZE_MAX, 1, &result));
    ASSERT_FALSE(sparse_size_add_overflow(SIZE_MAX - 1, 1, &result));
    ASSERT_TRUE(result == SIZE_MAX);
    ASSERT_TRUE(sparse_size_mul_overflow(SIZE_MAX / 2 + 1, 2, &result));
    ASSERT_TRUE(
        sparse_count_bytes_overflow(SIZE_MAX / sizeof(double) + 1, sizeof(double), &result));
    ASSERT_TRUE(sparse_count_bytes_overflow(SIZE_MAX / sizeof(idx_t) + 1, sizeof(idx_t), &result));
    ASSERT_FALSE(sparse_size_mul_overflow(8, 2, &result));
    ASSERT_EQ(result, 16);
    idx_t index = 0;
    if ((uintmax_t)SIZE_MAX >= (uintmax_t)IDX_MAX) {
        ASSERT_FALSE(sparse_size_to_idx_checked((size_t)IDX_MAX, &index));
        ASSERT_EQ(index, IDX_MAX);
    }
    if ((uintmax_t)SIZE_MAX > (uintmax_t)IDX_MAX) {
        size_t beyond = (size_t)IDX_MAX;
        ASSERT_FALSE(sparse_size_add_overflow(beyond, 1, &beyond));
        ASSERT_TRUE(sparse_size_to_idx_checked(beyond, &index));
    }
    s231_check_mm("symmetric-expanded-byte-overflow",
                  "%%MatrixMarket matrix coordinate real symmetric\n1 1 9223372036854775807\n",
                  SPARSE_IDX_BITS == 64 ? SPARSE_ERR_ALLOC : SPARSE_ERR_PARSE, 1, 0);
}

static void s231_check_loaded_fixture(const SparseMatrix *mat) {
    static const double expected[4][4] = {{6, 1, 0, 2}, {1, 5, -1, 0}, {0, -1, 4, 1}, {2, 0, 1, 7}};
    ASSERT_NOT_NULL(mat);
    if (!mat)
        return;
    ASSERT_EQ(sparse_rows(mat), 4);
    ASSERT_EQ(sparse_cols(mat), 4);
    ASSERT_EQ(sparse_nnz(mat), 12);
    for (idx_t row = 0; row < 4; row++)
        for (idx_t col = 0; col < 4; col++) {
            double value = sparse_get_phys(mat, row, col);
            ASSERT_TRUE(isfinite(value));
            ASSERT_NEAR(value, expected[row][col], 0.0);
        }
}

static void test_s231_mm_allocation_recovery(void) {
    static const char *const fixtures[] = {DATA_DIR "/s231_spd_sparse_4.mtx",
                                           DATA_DIR "/s231_route/symmetric-upper.mtx"};
    for (size_t fixture = 0; fixture < sizeof(fixtures) / sizeof(fixtures[0]); fixture++) {
        long successful_budget = -1;
        for (long budget = 0; budget < 64; budget++) {
            SparseMatrix *sentinel = sparse_create(1, 1);
            ASSERT_NOT_NULL(sentinel);
            if (!sentinel)
                return;
            SparseMatrix *out = sentinel;
            sparse_alloc_test_fail_after(budget);
            sparse_err_t err = sparse_load_mm(&out, fixtures[fixture]);
            void *probe = NULL;
            /* A successful probe means the loader consumed the failure hook.
             * On the first successful load the hook must still be armed. */
            sparse_err_t probe_err = sparse_malloc_array(1, 1, &probe);
            free(probe);
            sparse_alloc_test_reset();
            if (err == SPARSE_OK) {
                successful_budget = budget;
                ASSERT_ERR(probe_err, SPARSE_ERR_ALLOC);
                s231_check_loaded_fixture(out);
            } else {
                ASSERT_ERR(err, SPARSE_ERR_ALLOC);
                ASSERT_NULL(out);
                ASSERT_ERR(probe_err, SPARSE_OK);
            }
            if (out != sentinel)
                sparse_free(out);
            sparse_free(sentinel);

            /* A fresh load after every failure checks cleanup and file closure;
             * the expected entries are independent of the loader output. */
            out = NULL;
            ASSERT_ERR(sparse_load_mm(&out, fixtures[fixture]), SPARSE_OK);
            s231_check_loaded_fixture(out);
            sparse_free(out);
            if (successful_budget >= 0)
                break;
        }
        ASSERT_TRUE(successful_budget > 0);
        printf("    s231 load checked-allocation budget before success: fixture=%zu budget=%ld\n",
               fixture, successful_budget);
    }
}

#endif
