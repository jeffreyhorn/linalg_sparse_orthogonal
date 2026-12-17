/* Sprint 29 Day 8 (Item 5): feature-test macro for clock_gettime. */
#if !defined(_WIN32) && (!defined(_POSIX_C_SOURCE) || _POSIX_C_SOURCE < 199309L)
// NOLINTNEXTLINE(bugprone-reserved-identifier)
#define _POSIX_C_SOURCE 199309L
#endif

#include "sparse_cholesky.h"
#include "sparse_alloc_internal.h"
#include "sparse_analysis.h"
#include "sparse_chol_csc_internal.h"
#include "sparse_matrix_internal.h"
#include "sparse_matrix_state_internal.h"
#include "sparse_reorder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Sprint 29 Day 6 (Item 4): progress / cancel wiring (linked-list
 * backend only; CSC supernodal emissions deferred to a future sprint).
 * Internal entry point that takes the callback + user pointer; public
 * `sparse_cholesky_factor` delegates with NULL callback,
 * `sparse_cholesky_factor_opts` forwards opts. */
static sparse_err_t sparse_cholesky_factor_inner(SparseMatrix *mat,
                                                 sparse_progress_cb_t progress_cb,
                                                 void *progress_user);
static sparse_err_t s63_cholesky_dispatch_select_backend(const sparse_cholesky_opts_t *opts,
                                                         idx_t n, int *use_csc_out);
static sparse_err_t s63_cholesky_factor_opts_no_reorder_selected_backend(
    SparseMatrix *mat, const sparse_cholesky_opts_t *opts, int use_csc);
static sparse_err_t s62_cholesky_factor_reordered_working_copy(SparseMatrix *mat, idx_t *perm,
                                                               const sparse_cholesky_opts_t *opts,
                                                               int use_csc);

static void s62_cholesky_steal_factor_payload(SparseMatrix *dst, SparseMatrix *src) {
    if (!dst || !src)
        return;

    pool_free_all(&dst->pool);
    free(dst->row_headers);
    free(dst->col_headers);
    free(dst->row_perm);
    free(dst->inv_row_perm);
    free(dst->col_perm);
    free(dst->inv_col_perm);
    free(dst->factor_state);
    free(dst->reorder_perm);

    dst->row_headers = src->row_headers;
    dst->col_headers = src->col_headers;
    dst->row_perm = src->row_perm;
    dst->inv_row_perm = src->inv_row_perm;
    dst->col_perm = src->col_perm;
    dst->inv_col_perm = src->inv_col_perm;
    dst->pool = src->pool;
    dst->nnz = src->nnz;
    dst->cached_norm = src->cached_norm;
    dst->factor_norm = src->factor_norm;
    dst->factored = src->factored;
    dst->factor_state = src->factor_state;
    dst->reorder_perm = src->reorder_perm;

    src->row_headers = NULL;
    src->col_headers = NULL;
    src->row_perm = NULL;
    src->inv_row_perm = NULL;
    src->col_perm = NULL;
    src->inv_col_perm = NULL;
    src->pool.head = NULL;
    src->pool.current = NULL;
    src->pool.free_list = NULL;
    src->nnz = 0;
    src->factor_norm = -1.0;
    src->factored = 0;
    src->factor_state = NULL;
    src->reorder_perm = NULL;
}

/* Sprint 62 Day 10: reordered Cholesky one-shot calls now factor on a
 * temporary permuted working copy and publish the reordered/factored payload
 * back to the caller matrix only after success. */
static sparse_err_t s62_cholesky_factor_reordered_working_copy(SparseMatrix *mat, idx_t *perm,
                                                               const sparse_cholesky_opts_t *opts,
                                                               int use_csc) {
    if (!mat || !perm || !opts) {
        free(perm);
        return SPARSE_ERR_NULL;
    }

    SparseMatrix *PA = NULL;
    sparse_err_t err = sparse_permute(mat, perm, perm, &PA);
    if (err != SPARSE_OK) {
        free(perm);
        return err;
    }

    sparse_cholesky_opts_t work_opts = *opts;
    work_opts.reorder = SPARSE_REORDER_NONE;
    err = s63_cholesky_factor_opts_no_reorder_selected_backend(PA, &work_opts, use_csc);
    if (err != SPARSE_OK) {
        sparse_free(PA);
        free(perm);
        return err;
    }

    sparse_factor_state_replace_reorder_perm(PA, perm);
    s62_cholesky_steal_factor_payload(mat, PA);
    sparse_free(PA);
    return SPARSE_OK;
}

static sparse_err_t s63_cholesky_dispatch_select_backend(const sparse_cholesky_opts_t *opts,
                                                         idx_t n, int *use_csc_out) {
    if (!opts || !use_csc_out)
        return SPARSE_ERR_NULL;
    if (opts->backend != SPARSE_CHOL_BACKEND_AUTO &&
        opts->backend != SPARSE_CHOL_BACKEND_LINKED_LIST &&
        opts->backend != SPARSE_CHOL_BACKEND_CSC)
        return SPARSE_ERR_BADARG;

    int use_csc;
    switch (opts->backend) {
    case SPARSE_CHOL_BACKEND_LINKED_LIST:
        use_csc = 0;
        break;
    case SPARSE_CHOL_BACKEND_CSC:
        use_csc = 1;
        break;
    case SPARSE_CHOL_BACKEND_AUTO:
    default:
        use_csc = (n >= SPARSE_CSC_THRESHOLD);
        break;
    }

    *use_csc_out = use_csc;
    return SPARSE_OK;
}

static double s29_now_s(void) {
    struct timespec ts;
#ifdef _WIN32
    timespec_get(&ts, TIME_UTC);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static sparse_err_t s75_cholesky_emit_progress(sparse_progress_cb_t progress_cb,
                                               void *progress_user, const char *phase, idx_t step,
                                               idx_t total, double phase_start_s) {
    if (!progress_cb)
        return SPARSE_OK;
    sparse_progress_t p = {
        .phase = phase,
        .step = step,
        .total = total,
        .elapsed_s = s29_now_s() - phase_start_s,
    };
    if (progress_cb(&p, progress_user) != 0)
        return SPARSE_ERR_CANCELLED;
    return SPARSE_OK;
}

/* ─── Cholesky factorization ─────────────────────────────────────────── */

/*
 * Sparse Cholesky: A = L * L^T  (in-place, lower triangle only)
 *
 * Algorithm (left-looking / column-by-column):
 *   for k = 0 to n-1:
 *     L(k,k) = sqrt( A(k,k) - sum_{j<k} L(k,j)^2 )
 *     for each i > k where A(i,k) != 0 or fill-in occurs:
 *       L(i,k) = ( A(i,k) - sum_{j<k} L(i,j)*L(k,j) ) / L(k,k)
 *
 * We use a dense column accumulator for each column k to handle fill-in
 * efficiently, then write back nonzeros into the sparse structure.
 */
sparse_err_t sparse_cholesky_factor(SparseMatrix *mat) {
    const sparse_cholesky_opts_t opts = {
        .reorder = SPARSE_REORDER_NONE,
        .backend = SPARSE_CHOL_BACKEND_AUTO,
        .used_csc_path = NULL,
        .progress_cb = NULL,
        .progress_user = NULL,
    };
    return sparse_cholesky_factor_opts(mat, &opts);
}

static sparse_err_t sparse_cholesky_factor_inner(SparseMatrix *mat,
                                                 sparse_progress_cb_t progress_cb,
                                                 void *progress_user) {
    if (!mat)
        return SPARSE_ERR_NULL;
    idx_t n = mat->rows;
    if (n != mat->cols)
        return SPARSE_ERR_SHAPE;
    if (n == 0)
        return SPARSE_OK;

    /* Validate symmetry before allocating or modifying anything */
    if (!sparse_is_symmetric(mat, 1e-12))
        return SPARSE_ERR_NOT_SPD;

    /* Compute and cache ||A||_inf before factorization for relative tolerance */
    double anorm;
    sparse_err_t nerr = sparse_norminf(mat, &anorm);
    if (nerr != SPARSE_OK)
        return nerr;

    /* Dense accumulator for column k (indices k..n-1) */
    double *col_acc = calloc((size_t)n, sizeof(double));
    int *nz_row = calloc((size_t)n, sizeof(int));
    idx_t *nz_rows = malloc((size_t)n * sizeof(idx_t));
    if (!col_acc || !nz_row || !nz_rows) {
        free(col_acc);
        free(nz_row);
        free(nz_rows);
        return SPARSE_ERR_ALLOC;
    }

    sparse_err_t payload_err = sparse_factor_state_begin_cholesky(mat);
    if (payload_err != SPARSE_OK) {
        free(col_acc);
        free(nz_row);
        free(nz_rows);
        return payload_err;
    }
    sparse_factor_state_set_factor_norm(mat, anorm);

    /* Remove upper triangle entries (we only store L) */
    for (idx_t i = 0; i < n; i++) {
        Node *node = mat->row_headers[i];
        while (node) {
            Node *next = node->right;
            if (node->col > i) {
                sparse_insert(mat, i, node->col, 0.0); /* removes entry */
            }
            node = next;
        }
    }

    double phase_start_s = progress_cb ? s29_now_s() : 0.0;

    for (idx_t k = 0; k < n; k++) {
        /* Sprint 29 Day 6: progress + cancel check at top of each
         * column iteration.  Cancellation at step=0 leaves the
         * matrix's lower triangle in-place but does not restore the
         * removed upper triangle, because the structural strip ran
         * above this loop before the first emission. */
        if (progress_cb) {
            sparse_progress_t p = {
                .phase = "cholesky_factor",
                .step = k,
                .total = n,
                .elapsed_s = s29_now_s() - phase_start_s,
            };
            if (progress_cb(&p, progress_user) != 0) {
                free(col_acc);
                free(nz_row);
                free(nz_rows);
                return SPARSE_ERR_CANCELLED;
            }
        }

        /* Initialize accumulator with column k of current matrix (rows >= k).
         * Track nonzero rows in nz_rows[] / nz_row[] for O(nnz) flush. */
        idx_t nnz_rows = 0;
        Node *node = mat->col_headers[k];
        while (node) {
            if (node->row >= k) {
                col_acc[node->row] = node->value;
                if (!nz_row[node->row]) {
                    nz_row[node->row] = 1;
                    nz_rows[nnz_rows++] = node->row; // NOLINT(clang-analyzer-security.ArrayBound)
                }
            }
            node = node->down;
        }

        /* Subtract contributions from previously computed columns of L:
         * For each j < k where L(k,j) != 0:
         *   col_acc[i] -= L(i,j) * L(k,j) for all i >= k */
        Node *row_k = mat->row_headers[k];
        while (row_k) {
            idx_t j = row_k->col;
            if (j >= k) {
                row_k = row_k->right;
                continue;
            }
            double l_kj = row_k->value;

            /* Walk column j for entries L(i,j) with i >= k */
            Node *col_j = mat->col_headers[j];
            while (col_j) {
                if (col_j->row >= k) {
                    col_acc[col_j->row] -= col_j->value * l_kj;
                    if (!nz_row[col_j->row]) {
                        nz_row[col_j->row] = 1;
                        // NOLINTNEXTLINE(clang-analyzer-security.ArrayBound)
                        nz_rows[nnz_rows++] = col_j->row;
                    }
                }
                col_j = col_j->down;
            }
            row_k = row_k->right;
        }

        /* Diagonal: L(k,k) = sqrt(col_acc[k]) */
        if (col_acc[k] <= 0.0) {
            free(col_acc);
            free(nz_row);
            free(nz_rows);
            return SPARSE_ERR_NOT_SPD;
        }
        double l_kk = sqrt(col_acc[k]);

        /* Write L(k,k) */
        sparse_err_t err = sparse_insert(mat, k, k, l_kk);
        if (err != SPARSE_OK) {
            free(col_acc);
            free(nz_row);
            free(nz_rows);
            return err;
        }

        /* Off-diagonal: walk only rows with nonzero accumulator values */
        for (idx_t t = 0; t < nnz_rows; t++) {
            idx_t i = nz_rows[t];
            if (i <= k) {
                /* Reset tracking for row k (diagonal already handled) */
                col_acc[i] = 0.0;
                nz_row[i] = 0;
                continue;
            }
            double l_ik = col_acc[i] / l_kk;
            if (fabs(l_ik) < DROP_TOL * l_kk) {
                /* Drop small fill-in; remove if entry exists */
                if (sparse_get_phys(mat, i, k) != 0.0)
                    sparse_insert(mat, i, k, 0.0);
            } else {
                err = sparse_insert(mat, i, k, l_ik);
                if (err != SPARSE_OK) {
                    free(col_acc);
                    free(nz_row);
                    free(nz_rows);
                    return err;
                }
            }
            col_acc[i] = 0.0;
            nz_row[i] = 0;
        }
    }

    free(col_acc);
    free(nz_row);
    free(nz_rows);
    sparse_factor_state_set_factored(mat, 1);
    return SPARSE_OK;
}

/* ─── Cholesky factorization with options ────────────────────────────── */

sparse_err_t sparse_cholesky_factor_opts(SparseMatrix *mat, const sparse_cholesky_opts_t *opts) {
    if (!mat || !opts)
        return SPARSE_ERR_NULL;
    idx_t n = mat->rows;
    if (n != mat->cols)
        return SPARSE_ERR_SHAPE;
    int reorder_requested = (opts->reorder != SPARSE_REORDER_NONE) ? 1 : 0;
    int use_csc = 0;

    /* Precondition check (matches `sparse_analyze`): reject non-
     * identity row/col permutations and already-factored inputs.
     * Without this, the CSC branch — which routes through
     * `sparse_analyze` — would raise SPARSE_ERR_BADARG on inputs
     * that the linked-list branch (`sparse_cholesky_factor`) would
     * silently accept (or silently mis-factor on non-identity
     * perms).  Enforcing the same contract on both paths means the
     * error a caller sees no longer depends on how `n` compares to
     * `SPARSE_CSC_THRESHOLD`. */
    if (sparse_matrix_require_original_state(mat) != SPARSE_OK)
        return SPARSE_ERR_BADARG;

    sparse_err_t dispatch_err = s63_cholesky_dispatch_select_backend(opts, n, &use_csc);
    if (dispatch_err != SPARSE_OK)
        return dispatch_err;

    if (opts->used_csc_path)
        *opts->used_csc_path = use_csc ? 1 : 0;

    /* Apply fill-reducing reordering if requested.  Sprint 62 Day 10 keeps
     * the caller-owned matrix untouched until the reordered one-shot factor
     * attempt actually succeeds. */
    if (reorder_requested && n > 1) {
        idx_t *perm = malloc((size_t)n * sizeof(idx_t));
        if (!perm)
            return SPARSE_ERR_ALLOC;

        sparse_err_t err;
        switch (opts->reorder) {
        case SPARSE_REORDER_RCM:
            err = sparse_reorder_rcm(mat, perm);
            break;
        case SPARSE_REORDER_AMD:
            err = sparse_reorder_amd(mat, perm);
            break;
        case SPARSE_REORDER_ND:
            err = sparse_reorder_nd(mat, perm);
            break;
        default:
            free(perm);
            return SPARSE_ERR_BADARG;
        }

        if (err != SPARSE_OK) {
            free(perm);
            return err;
        }
        return s62_cholesky_factor_reordered_working_copy(mat, perm, opts, use_csc);
    }

    return s63_cholesky_factor_opts_no_reorder_selected_backend(mat, opts, use_csc);
}

static sparse_err_t s63_cholesky_factor_opts_no_reorder_selected_backend(
    SparseMatrix *mat, const sparse_cholesky_opts_t *opts, int use_csc) {
    if (!mat || !opts)
        return SPARSE_ERR_NULL;

    /* Clear any previous reorder permutation before no-reorder factorization. */
    sparse_factor_state_replace_reorder_perm(mat, NULL);

    if (!use_csc)
        return sparse_cholesky_factor_inner(mat, opts->progress_cb, opts->progress_user);

    double csc_phase_start_s = opts->progress_cb ? s29_now_s() : 0.0;
    const idx_t csc_total_steps = 4;
    sparse_err_t progress_err =
        s75_cholesky_emit_progress(opts->progress_cb, opts->progress_user, "cholesky_factor_csc", 0,
                                   csc_total_steps, csc_phase_start_s);
    if (progress_err != SPARSE_OK)
        return progress_err;

    /* CSC path: analyse, convert with the full symbolic L pattern,
     * factor via the batched supernodal kernel, transplant the result
     * back into `mat`.  After the reorder + transplant above mat lives
     * in the final coordinate space, so we run the symbolic analysis
     * with REORDER_NONE — the ordering has already been folded in.
     * `chol_csc_from_sparse_with_analysis` pre-populates the full
     * sym_L pattern (Sprint 18 Day 12), which the supernodal extract
     * requires to see every fill row of each supernode's panel. */
    sparse_analysis_opts_t an_opts = {
        .factor_type = SPARSE_FACTOR_CHOLESKY,
        .reorder = SPARSE_REORDER_NONE,
    };
    sparse_analysis_t an = {0};
    sparse_err_t err = sparse_analyze(mat, &an_opts, &an);
    if (err != SPARSE_OK)
        return err;

    progress_err =
        s75_cholesky_emit_progress(opts->progress_cb, opts->progress_user, "cholesky_factor_csc", 1,
                                   csc_total_steps, csc_phase_start_s);
    if (progress_err != SPARSE_OK) {
        sparse_analysis_free(&an);
        return progress_err;
    }

    CholCsc *L_csc = NULL;
    err = chol_csc_from_sparse_with_analysis(mat, &an, &L_csc);
    if (err != SPARSE_OK) {
        sparse_analysis_free(&an);
        return err;
    }

    progress_err =
        s75_cholesky_emit_progress(opts->progress_cb, opts->progress_user, "cholesky_factor_csc", 2,
                                   csc_total_steps, csc_phase_start_s);
    if (progress_err != SPARSE_OK) {
        chol_csc_free(L_csc);
        sparse_analysis_free(&an);
        return progress_err;
    }

    err = chol_csc_eliminate_supernodal(L_csc, SPARSE_CSC_SUPERNODE_MIN_SIZE);
    if (err != SPARSE_OK) {
        chol_csc_free(L_csc);
        sparse_analysis_free(&an);
        return err;
    }

    progress_err =
        s75_cholesky_emit_progress(opts->progress_cb, opts->progress_user, "cholesky_factor_csc", 3,
                                   csc_total_steps, csc_phase_start_s);
    if (progress_err != SPARSE_OK) {
        chol_csc_free(L_csc);
        sparse_analysis_free(&an);
        return progress_err;
    }

    sparse_err_t payload_err = sparse_factor_state_begin_cholesky(mat);
    if (payload_err != SPARSE_OK) {
        chol_csc_free(L_csc);
        sparse_analysis_free(&an);
        return payload_err;
    }

    /* Writeback overwrites mat's storage with L and re-publishes the
     * reorder perm.  We pass mat->reorder_perm so writeback preserves
     * the same permutation values / ordering semantics the linked-list
     * path publishes; the perm pointer itself is replaced with a fresh
     * `perm_copy` inside `chol_csc_writeback_to_sparse`, so callers
     * must not rely on pointer identity across this call. */
    err = chol_csc_writeback_to_sparse(L_csc, mat, mat->reorder_perm);
    chol_csc_free(L_csc);
    sparse_analysis_free(&an);
    return err;
}

/* ─── Cholesky solve ─────────────────────────────────────────────────── */

sparse_err_t sparse_cholesky_solve(const SparseMatrix *mat, const double *b, double *x) {
    if (!mat || !b || !x)
        return SPARSE_ERR_NULL;
    if (sparse_matrix_require_factored_state(mat) != SPARSE_OK)
        return SPARSE_ERR_BADARG;
    idx_t n = mat->rows;
    const idx_t *rperm = mat->reorder_perm;

    double *y = NULL;
    if (sparse_malloc_idx_array(n, sizeof(double), (void **)&y) != SPARSE_OK)
        return SPARSE_ERR_ALLOC;
    double *b_perm = NULL;
    if (rperm) {
        if (sparse_malloc_idx_array(n, sizeof(double), (void **)&b_perm) != SPARSE_OK) {
            free(y);
            return SPARSE_ERR_ALLOC;
        }
    }
    if (!y) {
        free(b_perm);
        return SPARSE_ERR_ALLOC;
    }

    /* If reorder permutation exists, permute b */
    const double *b_eff = b;
    if (rperm) {
        for (idx_t i = 0; i < n; i++)
            b_perm[i] = b[rperm[i]];
        b_eff = b_perm;
    }

    /* Singularity threshold: relative to ||L||_inf ≈ sqrt(||A||_inf).
     * L entries scale as sqrt of A entries in Cholesky, so use the
     * square root of the original matrix norm as reference. */
    double factor_norm = sparse_factor_state_factor_norm(mat);
    double l_norm = (factor_norm > 0.0) ? sqrt(factor_norm) : 0.0;
    double sing_tol = sparse_rel_tol(l_norm, DROP_TOL);

    /* Forward substitution: solve L*y = b_eff
     * L is lower triangular stored in lower triangle (physical indices).
     * y[i] = (b[i] - sum_{j<i} L(i,j)*y[j]) / L(i,i) */
    for (idx_t i = 0; i < n; i++) {
        double sum = 0.0;
        double l_ii = 0.0;
        Node *node = mat->row_headers[i];
        while (node) {
            if (node->col < i)
                sum += node->value * y[node->col]; // NOLINT(clang-analyzer-security.ArrayBound)
            else if (node->col == i)
                l_ii = node->value;
            node = node->right;
        }
        if (fabs(l_ii) < sing_tol) {
            free(y);
            free(b_perm);
            return SPARSE_ERR_SINGULAR;
        }
        y[i] = (b_eff[i] - sum) / l_ii;
    }

    /* Backward substitution: solve L^T*x = y
     * L^T is upper triangular. L^T(i,j) = L(j,i).
     * x[i] = (y[i] - sum_{j>i} L(j,i)*x[j]) / L(i,i)
     * Walk column i to find L entries with row > i (these are L^T entries). */
    for (idx_t i = n - 1; i >= 0; i--) {
        double sum = 0.0;
        double l_ii = 0.0;
        Node *node = mat->col_headers[i];
        while (node) {
            if (node->row > i)
                sum += node->value * x[node->row];
            else if (node->row == i)
                l_ii = node->value;
            node = node->down;
        }
        if (fabs(l_ii) < sing_tol) {
            free(y);
            free(b_perm);
            return SPARSE_ERR_SINGULAR;
        }
        x[i] = (y[i] - sum) / l_ii; // NOLINT(clang-analyzer-core.UndefinedBinaryOperatorResult)
    }

    /* If reorder permutation exists, unpermute x */
    if (rperm) {
        memcpy(y, x, (size_t)n * sizeof(double)); /* reuse y as temp */
        for (idx_t i = 0; i < n; i++)
            x[rperm[i]] = y[i];
    }

    free(y);
    free(b_perm);
    return SPARSE_OK;
}
