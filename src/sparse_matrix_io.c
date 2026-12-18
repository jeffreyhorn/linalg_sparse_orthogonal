#include "sparse_alloc_internal.h"
#include "sparse_errno_internal.h"
#include "sparse_matrix_internal.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Parse a nonnegative index without scanf's out-of-range integer conversion.
 * Keep the accumulator representable before every multiply/add. */
static int sparse_mm_parse_index(const char **cursor, idx_t *out) {
    const unsigned char *p = (const unsigned char *)*cursor;
    while (*p && isspace(*p))
        p++;
    if (*p == '+')
        p++;
    /* Decimal Matrix Market indices use ASCII digits. Explicit bounds also
     * keep the terminating NUL out of libc's classification table lookup. */
    if (*p < '0' || *p > '9')
        return 0;
    uintmax_t value = 0;
    while (*p >= '0' && *p <= '9') {
        unsigned digit = (unsigned)(*p - '0');
        if (value > ((uintmax_t)IDX_MAX - digit) / 10)
            return 0;
        value = value * 10 + digit;
        p++;
    }
    if (*p && !isspace(*p))
        return 0;
    *out = (idx_t)value;
    *cursor = (const char *)p;
    return 1;
}

static sparse_err_t sparse_mm_read_index(FILE *fp, idx_t *out) {
    char token[128];
    size_t length = 0;
    int too_long = 0;
    int ch;
    do {
        ch = fgetc(fp);
    } while (ch != EOF && isspace((unsigned char)ch));
    while (ch != EOF && !isspace((unsigned char)ch)) {
        if (length < sizeof(token) - 1)
            token[length++] = (char)ch;
        else
            too_long = 1;
        ch = fgetc(fp);
    }
    if (ferror(fp)) {
        sparse_set_errno_(errno);
        return SPARSE_ERR_IO;
    }
    token[length] = '\0';
    if (too_long || length == 0)
        return SPARSE_ERR_PARSE;
    const char *cursor = token;
    return sparse_mm_parse_index(&cursor, out) && cursor == token + length ? SPARSE_OK
                                                                           : SPARSE_ERR_PARSE;
}

/* Consume the complete record even when it exceeds the bounded buffer. Never
 * let a truncated token or embedded NUL masquerade as valid metadata. */
static sparse_err_t sparse_mm_read_record(FILE *fp, char *line, size_t capacity, size_t *length) {
    int invalid = 0;
    int ch;
    *length = 0;
    while ((ch = fgetc(fp)) != EOF && ch != '\n') {
        if (ch == '\0')
            invalid = 1;
        if (*length < capacity - 1)
            line[(*length)++] = (char)ch;
        else
            invalid = 1;
    }
    line[*length] = '\0';
    if (ferror(fp)) {
        sparse_set_errno_(errno);
        return SPARSE_ERR_IO;
    }
    return invalid || (ch == EOF && *length == 0) ? SPARSE_ERR_PARSE : SPARSE_OK;
}

sparse_err_t sparse_save_mm(const SparseMatrix *mat, const char *filename) {
    if (!mat || !filename)
        return SPARSE_ERR_NULL;

    FILE *fp = fopen(filename, "w");
    if (!fp) {
        sparse_set_errno_(errno);
        return SPARSE_ERR_IO;
    }

    if (sparse_stream_printf_checked(fp, "%%%%MatrixMarket matrix coordinate real general\n") !=
            SPARSE_OK ||
        sparse_stream_printf_checked(fp, "%" SPARSE_PRIDX " %" SPARSE_PRIDX " %" SPARSE_PRIDX "\n",
                                     mat->rows, mat->cols, mat->nnz) != SPARSE_OK) {
        fclose(fp);
        return SPARSE_ERR_IO;
    }

    for (idx_t log_i = 0; log_i < mat->rows; log_i++) {
        idx_t phys_i = mat->row_perm[log_i];
        Node *node = mat->row_headers[phys_i];
        while (node) {
            idx_t log_j = mat->inv_col_perm[node->col];
            if (sparse_stream_printf_checked(fp, "%" SPARSE_PRIDX " %" SPARSE_PRIDX " %.15g\n",
                                             log_i + 1, log_j + 1, node->value) != SPARSE_OK) {
                fclose(fp);
                return SPARSE_ERR_IO;
            }
            node = node->right;
        }
    }

    if (fclose(fp) != 0) {
        sparse_set_errno_(errno);
        return SPARSE_ERR_IO;
    }
    sparse_set_errno_(0);
    return SPARSE_OK;
}

sparse_err_t sparse_load_mm(SparseMatrix **mat_out, const char *filename) {
    SparseBuildEntry *entries = NULL;
    if (!mat_out || !filename)
        return SPARSE_ERR_NULL;
    *mat_out = NULL;

    FILE *fp = fopen(filename, "r");
    if (!fp) {
        sparse_set_errno_(errno);
        return SPARSE_ERR_IO;
    }

    char line[1024];
    if (!fgets(line, (int)sizeof(line), fp)) {
        if (ferror(fp)) {
            sparse_set_errno_(errno);
            fclose(fp);
            return SPARSE_ERR_IO;
        }
        fclose(fp);
        return SPARSE_ERR_PARSE; /* empty file */
    }

    if (strstr(line, "MatrixMarket") == NULL || strstr(line, "coordinate") == NULL) {
        fclose(fp);
        return SPARSE_ERR_PARSE;
    }

    /* Detect symmetric and pattern-only formats from the header */
    int is_symmetric = (strstr(line, "symmetric") != NULL);
    int is_pattern = (strstr(line, "pattern") != NULL);

    /* Skip comment lines */
    size_t record_length = 0;
    sparse_err_t record_err;
    do {
        record_err = sparse_mm_read_record(fp, line, sizeof(line), &record_length);
    } while (record_err == SPARSE_OK && line[0] == '%');

    idx_t m, n, nnz_file;
    const char *cursor = line;
    if (record_err != SPARSE_OK || !sparse_mm_parse_index(&cursor, &m) ||
        !sparse_mm_parse_index(&cursor, &n) || !sparse_mm_parse_index(&cursor, &nnz_file)) {
        fclose(fp);
        return record_err == SPARSE_ERR_IO ? SPARSE_ERR_IO : SPARSE_ERR_PARSE;
    }
    while (cursor < line + record_length && isspace((unsigned char)*cursor))
        cursor++;
    if (cursor != line + record_length) {
        fclose(fp);
        return SPARSE_ERR_PARSE;
    }
    if (m <= 0 || n <= 0 || (is_symmetric && m != n)) {
        fclose(fp);
        return SPARSE_ERR_PARSE;
    }

    size_t nnz_file_count = 0;
    size_t triplet_capacity = 0;
    if (sparse_idx_to_size_checked(nnz_file, &nnz_file_count) ||
        sparse_size_mul_overflow(nnz_file_count, is_symmetric ? 2U : 1U, &triplet_capacity)) {
        fclose(fp);
        return SPARSE_ERR_ALLOC;
    }
    if (sparse_malloc_array(triplet_capacity, sizeof(*entries), (void **)&entries) != SPARSE_OK) {
        fclose(fp);
        return SPARSE_ERR_ALLOC;
    }

    size_t entry_count = 0;
    for (idx_t k = 0; k < nnz_file; k++) {
        idx_t i, j;
        sparse_scalar_t v = 1.0; /* default for pattern matrices */
        sparse_err_t index_err = sparse_mm_read_index(fp, &i);
        if (index_err == SPARSE_OK)
            index_err = sparse_mm_read_index(fp, &j);
        if (index_err != SPARSE_OK) {
            free(entries);
            fclose(fp);
            return index_err;
        }
        if (!is_pattern) {
            if (fscanf(fp, "%lf", &v) != 1) {
                sparse_err_t ioerr =
                    ferror(fp) ? (sparse_set_errno_(errno), SPARSE_ERR_IO) : SPARSE_ERR_PARSE;
                free(entries);
                fclose(fp);
                return ioerr;
            }
        }
        if (i <= 0 || j <= 0) {
            free(entries);
            fclose(fp);
            return SPARSE_ERR_PARSE;
        }
        i--; /* 1-based -> 0-based */
        j--;
        if (i >= m || j >= n) {
            free(entries);
            fclose(fp);
            return SPARSE_ERR_PARSE;
        }
        {
            idx_t order = 0;
            if (entry_count >= triplet_capacity ||
                sparse_size_to_idx_checked(entry_count, &order)) {
                free(entries);
                fclose(fp);
                return SPARSE_ERR_ALLOC;
            }
            entries[entry_count++] = (SparseBuildEntry){
                .row = i,
                .col = j,
                .value = v,
                .order = order,
            };
            /* For symmetric matrices, also insert the mirror entry */
            if (is_symmetric && i != j) {
                if (entry_count >= triplet_capacity ||
                    sparse_size_to_idx_checked(entry_count, &order)) {
                    free(entries);
                    fclose(fp);
                    return SPARSE_ERR_ALLOC;
                }
                entries[entry_count++] = (SparseBuildEntry){
                    .row = j,
                    .col = i,
                    .value = v,
                    .order = order,
                };
            }
        }
    }

    if (fclose(fp) != 0) {
        sparse_set_errno_(errno);
        free(entries);
        return SPARSE_ERR_IO;
    }

    idx_t entry_count_idx = 0;
    if (sparse_size_to_idx_checked(entry_count, &entry_count_idx)) {
        free(entries);
        return SPARSE_ERR_ALLOC;
    }

    SparseMatrix *mat = NULL;
    sparse_err_t build_err = sparse_matrix_build_from_entries(m, n, entries, entry_count_idx,
                                                              /*entries_sorted=*/0, &mat);
    free(entries);
    if (build_err != SPARSE_OK)
        return build_err;

    sparse_set_errno_(0);
    *mat_out = mat;
    return SPARSE_OK;
}
