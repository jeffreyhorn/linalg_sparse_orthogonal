#include "sparse_alloc_internal.h"
#include "sparse_iterative.h"
#include "sparse_iterative_internal.h"
#include "sparse_matrix_internal.h"
#include "sparse_vector.h"
#include <stdint.h>
#include <stdlib.h>

/*
 * Iterative block-solver implementations. Scalar CG, GMRES, MINRES, and
 * BiCGStab remain in their scalar owners; this file owns the multiple-RHS
 * public entry points and their per-column adapter glue.
 */

/* ═══════════════════════════════════════════════════════════════════════
 * Block Conjugate Gradient (multiple RHS)
 * ═══════════════════════════════════════════════════════════════════════ */

sparse_err_t sparse_cg_solve_block(const SparseMatrix *A, const double *B, idx_t nrhs, double *X,
                                   const sparse_iter_opts_t *opts, sparse_precond_fn precond,
                                   const void *precond_ctx, sparse_iter_result_t *result) {
    s85_iter_result_reset(result);

    if (!A || !B || !X)
        return SPARSE_ERR_NULL;
    if (nrhs < 0)
        return SPARSE_ERR_BADARG;
    if (sparse_rows(A) != sparse_cols(A))
        return SPARSE_ERR_SHAPE;

    const sparse_iter_opts_t *o = opts ? opts : s85_iter_cg_defaults();
    if (!s229_iter_cg_opts_valid(o))
        return SPARSE_ERR_BADARG;
    if (nrhs == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }

    idx_t n = sparse_rows(A);
    if (n == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }

    /* Upfront overflow guards — must run before any n*k pointer arithmetic */
    size_t n_size = 0;
    size_t nrhs_size = 0;
    size_t blk = 0;
    if (sparse_idx_to_size_checked(n, &n_size) || sparse_idx_to_size_checked(nrhs, &nrhs_size) ||
        sparse_size_mul_overflow(n_size, nrhs_size, &blk))
        return SPARSE_ERR_ALLOC;
    if (blk > (size_t)INT32_MAX)
        return SPARSE_ERR_ALLOC;
    if (!s217_iter_vector_finite(B, (idx_t)blk) || !s217_iter_vector_finite(X, (idx_t)blk))
        return SPARSE_ERR_BADARG;

    sparse_iter_workspace_t workspace;
    sparse_block_cg_workspace_view_t block_ws;
    sparse_iter_workspace_init(&workspace);
    sparse_err_t prepare_err =
        sparse_iter_workspace_prepare_block_cg(&workspace, n, nrhs, &block_ws);
    if (prepare_err != SPARSE_OK) {
        sparse_iter_workspace_free(&workspace);
        return prepare_err;
    }
    double *R = block_ws.R;
    double *Z = block_ws.Z;
    double *P = block_ws.P;
    double *AP = block_ws.AP;
    double *bnorms = block_ws.bnorms;
    double *rz = block_ws.rz;
    int *conv = block_ws.conv;
    double *rnorms = block_ws.rnorms;

    enum {
        BLOCK_CG_ACTIVE = 0,
        BLOCK_CG_CONVERGED = 1,
        BLOCK_CG_BROKEN = 2,
    };
    stag_tracker_t stag = {0};
    if (sparse_iter_stag_init(&stag, o->stagnation_window) != SPARSE_OK) {
        sparse_iter_workspace_free(&workspace);
        return SPARSE_ERR_ALLOC;
    }
    reshist_t rh = reshist_make(o->residual_history, o->residual_history_len);
    idx_t completed = 0;
    int any_breakdown = 0;
    int stagnated = 0;

    /* Compute ||B(:,k)|| for each column */
    for (idx_t k = 0; k < nrhs; k++) {
        size_t off = n_size * (size_t)k;
        bnorms[k] = vec_norm2(&B[off], n);
        if (!isfinite(bnorms[k])) {
            s217_iter_numeric_result(result, 0, 0);
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return SPARSE_ERR_NUMERIC;
        }
        if (bnorms[k] == 0.0) {
            vec_zero(&X[off], n);
            bnorms[k] = 1.0; /* avoid div-by-zero; already converged */
        }
    }

    /* R = B - A*X (initial residual for all columns) */
    {
        sparse_err_t mv_err = sparse_matvec_block(A, X, nrhs, AP);
        if (mv_err != SPARSE_OK) {
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return mv_err;
        }
    }
    for (idx_t k = 0; k < nrhs; k++)
        for (idx_t i = 0; i < n; i++)
            R[i + n * k] = B[i + n * k] - AP[i + n * k];

    int all_converged = 0;
    for (idx_t k = 0; k < nrhs; k++) {
        rnorms[k] = vec_norm2(&R[n * k], n);
        double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
        if (!isfinite(rel))
            goto block_cg_numeric_failure;
        if (rel <= o->tol) {
            conv[k] = BLOCK_CG_CONVERGED;
            vec_zero(&P[n * k], n);
            continue;
        }
        if (o->max_iter == 0) {
            vec_zero(&P[n * k], n);
            continue;
        }
        if (precond) {
            sparse_err_t perr = precond(precond_ctx, n, &R[n * k], &Z[n * k]); // NOLINT
            if (perr != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return perr;
            }
        } else {
            vec_copy(&R[n * k], &Z[n * k], n); // NOLINT
        }
        vec_copy(&Z[n * k], &P[n * k], n);
        rz[k] = vec_dot(&R[n * k], &Z[n * k], n);
        if (!isfinite(rz[k]))
            goto block_cg_numeric_failure;
        if (rz[k] < 0.0) {
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return SPARSE_ERR_BADARG;
        }
        if (rz[k] <= sparse_rel_tol(0, DROP_TOL)) {
            conv[k] = BLOCK_CG_BROKEN;
            any_breakdown = 1;
            vec_zero(&P[n * k], n);
        }
    }

    double block_cg_phase_start_s = o->progress_cb ? s29_iter_now_s() : 0.0;
    for (idx_t attempt = 0; attempt < o->max_iter; attempt++) {
        idx_t active_columns = 0;
        double max_preupdate_rel = 0.0;
        double max_current_rel = 0.0;
        for (idx_t k = 0; k < nrhs; k++) {
            double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
            if (rel > max_current_rel)
                max_current_rel = rel;
            if (conv[k] != BLOCK_CG_ACTIVE)
                continue;
            if (rel <= o->tol) {
                conv[k] = BLOCK_CG_CONVERGED;
                vec_zero(&P[n * k], n);
                continue;
            }
            active_columns++;
            if (rel > max_preupdate_rel)
                max_preupdate_rel = rel;
        }
        if (active_columns == 0)
            break;

        if (o->progress_cb) {
            sparse_progress_t progress = {
                .phase = "cg",
                .step = completed,
                .total = o->max_iter,
                .elapsed_s = s29_iter_now_s() - block_cg_phase_start_s,
            };
            if (o->progress_cb(&progress, o->progress_user) != 0) {
                s229_iter_terminal_result(result, completed, max_current_rel, 0, stagnated,
                                          any_breakdown, s229_iter_history_published_count(&rh));
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return SPARSE_ERR_CANCELLED;
            }
        }
        iter_report(o->callback, o->callback_ctx, o->verbose, "CG", completed, max_preupdate_rel);

        /* AP = A*P (shared SpMV for all columns) */
        {
            sparse_err_t mv_err = sparse_matvec_block(A, P, nrhs, AP);
            if (mv_err != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return mv_err;
            }
        }

        int any_updated = 0;
        for (idx_t k = 0; k < nrhs; k++) {
            if (conv[k] != BLOCK_CG_ACTIVE)
                continue;

            /* alpha = rz / (P^T * AP) */
            double pAp = vec_dot(&P[n * k], &AP[n * k], n);
            if (!isfinite(pAp))
                goto block_cg_numeric_failure;
            if (pAp <= sparse_rel_tol(0, DROP_TOL)) {
                conv[k] = BLOCK_CG_BROKEN;
                any_breakdown = 1;
                vec_zero(&P[n * k], n);
                continue;
            }
            double alpha = rz[k] / pAp;
            if (!isfinite(alpha))
                goto block_cg_numeric_failure;

            /* X(:,k) += alpha * P(:,k) */
            vec_axpy(alpha, &P[n * k], &X[n * k], n);

            /* R(:,k) -= alpha * AP(:,k) */
            vec_axpy(-alpha, &AP[n * k], &R[n * k], n);

            if (!s217_iter_vector_finite(&X[n * k], n) || !s217_iter_vector_finite(&R[n * k], n))
                goto block_cg_numeric_failure;
            if (!any_updated) {
                any_updated = 1;
                completed++;
            }
            rnorms[k] = vec_norm2(&R[n * k], n);
            double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
            if (!isfinite(rel))
                goto block_cg_numeric_failure;
            if (rel <= o->tol) {
                conv[k] = BLOCK_CG_CONVERGED;
                vec_zero(&P[n * k], n);
            }
        }

        if (!any_updated)
            break;

        double max_postupdate_rel = 0.0;
        for (idx_t k = 0; k < nrhs; k++) {
            double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
            if (!isfinite(rel))
                goto block_cg_numeric_failure;
            if (rel > max_postupdate_rel)
                max_postupdate_rel = rel;
        }
        reshist_record(&rh, max_postupdate_rel);
        if (completed == o->max_iter)
            break;

        active_columns = 0;
        for (idx_t k = 0; k < nrhs; k++) {
            if (conv[k] == BLOCK_CG_ACTIVE)
                active_columns++;
        }
        if (active_columns == 0)
            break;

        sparse_iter_stag_record(&stag, max_postupdate_rel);
        if (sparse_iter_stag_check(&stag)) {
            stagnated = 1;
            break;
        }

        for (idx_t k = 0; k < nrhs; k++) {
            if (conv[k] != BLOCK_CG_ACTIVE)
                continue;
            /* Z(:,k) = M^{-1} * R(:,k) */
            if (precond) {
                sparse_err_t perr = precond(precond_ctx, n, &R[n * k], &Z[n * k]);
                if (perr != SPARSE_OK) {
                    sparse_iter_stag_free(&stag);
                    sparse_iter_workspace_free(&workspace);
                    return perr;
                }
            } else {
                vec_copy(&R[n * k], &Z[n * k], n);
            }

            /* beta = rz_new / rz_old */
            double rz_new = vec_dot(&R[n * k], &Z[n * k], n);
            if (!isfinite(rz_new))
                goto block_cg_numeric_failure;
            if (rz_new < 0.0) {
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return SPARSE_ERR_BADARG;
            }
            if (rz_new <= sparse_rel_tol(0, DROP_TOL)) {
                conv[k] = BLOCK_CG_BROKEN;
                any_breakdown = 1;
                vec_zero(&P[n * k], n);
                continue;
            }
            double beta = rz_new / rz[k];
            if (!isfinite(beta))
                goto block_cg_numeric_failure;

            /* P(:,k) = Z(:,k) + beta * P(:,k) */
            for (idx_t i = 0; i < n; i++)
                P[i + n * k] = Z[i + n * k] + beta * P[i + n * k];

            rz[k] = rz_new;
        }
    }

    /* Recompute true residuals before publishing an aggregate status. */
    if (!s217_iter_vector_finite(X, (idx_t)blk))
        goto block_cg_numeric_failure;
    sparse_err_t final_mv_err = sparse_matvec_block(A, X, nrhs, AP);
    if (final_mv_err != SPARSE_OK) {
        sparse_iter_stag_free(&stag);
        sparse_iter_workspace_free(&workspace);
        return final_mv_err;
    }
    all_converged = 1;
    for (idx_t k = 0; k < nrhs; k++) {
        for (idx_t i = 0; i < n; i++)
            R[i + n * k] = B[i + n * k] - AP[i + n * k];
        rnorms[k] = vec_norm2(&R[n * k], n);
        double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
        if (!isfinite(rel))
            goto block_cg_numeric_failure;
        if (!(rel <= o->tol))
            all_converged = 0;
    }

    /* Report the maximum true relative residual across columns. */
    double max_res = 0.0;
    for (idx_t k = 0; k < nrhs; k++) {
        double rel = s217_iter_relative_residual(rnorms[k], bnorms[k]);
        if (rel > max_res)
            max_res = rel;
    }
    s229_iter_terminal_result(result, completed, max_res, all_converged, stagnated, any_breakdown,
                              s229_iter_history_published_count(&rh));

    sparse_iter_stag_free(&stag);
    sparse_iter_workspace_free(&workspace);
    return all_converged ? SPARSE_OK : SPARSE_ERR_NOT_CONVERGED;

block_cg_numeric_failure:
    s229_iter_terminal_result(result, completed, NAN, 0, stagnated, any_breakdown,
                              s229_iter_history_published_count(&rh));
    sparse_iter_stag_free(&stag);
    sparse_iter_workspace_free(&workspace);
    return SPARSE_ERR_NUMERIC;
}

typedef sparse_err_t (*iter_block_column_solver_fn)(const SparseMatrix *A, const double *b,
                                                    double *x, const void *opts,
                                                    sparse_precond_fn precond,
                                                    const void *precond_ctx,
                                                    sparse_iter_result_t *result);

static sparse_err_t solve_block_independent_columns(const SparseMatrix *A, const double *B,
                                                    idx_t nrhs, double *X, idx_t n,
                                                    const void *opts, sparse_precond_fn precond,
                                                    const void *precond_ctx,
                                                    sparse_iter_result_t *result,
                                                    iter_block_column_solver_fn solve_column) {
    idx_t max_iters = 0;
    double max_residual = 0.0;
    int all_converged = 1;
    int any_stagnated = 0;
    int any_breakdown = 0;
    int any_numeric_failure = 0;
    sparse_err_t worst_err = SPARSE_OK;

    for (idx_t k = 0; k < nrhs; k++) {
        size_t off = (size_t)n * (size_t)k;
        sparse_iter_result_t col_result = {0, 0.0, 0, 0, 0, 0};
        sparse_err_t err =
            solve_column(A, &B[off], &X[off], opts, precond, precond_ctx, &col_result);

        if (col_result.iterations > max_iters)
            max_iters = col_result.iterations;
        if (err == SPARSE_ERR_NUMERIC || !isfinite(col_result.residual_norm))
            any_numeric_failure = 1;
        else if (col_result.residual_norm > max_residual)
            max_residual = col_result.residual_norm;
        if (!col_result.converged)
            all_converged = 0;
        if (col_result.stagnated)
            any_stagnated = 1;
        if (col_result.breakdown)
            any_breakdown = 1;

        if (err != SPARSE_OK && err != SPARSE_ERR_NOT_CONVERGED && worst_err == SPARSE_OK)
            worst_err = err;
    }

    if (result) {
        result->iterations = max_iters;
        result->residual_norm = any_numeric_failure ? NAN : max_residual;
        result->converged = all_converged && !any_numeric_failure;
        result->stagnated = any_stagnated;
        result->breakdown = any_breakdown;
    }

    if (any_numeric_failure)
        return SPARSE_ERR_NUMERIC;
    if (worst_err != SPARSE_OK)
        return worst_err;
    return all_converged ? SPARSE_OK : SPARSE_ERR_NOT_CONVERGED;
}

static sparse_err_t solve_block_gmres_column(const SparseMatrix *A, const double *b, double *x,
                                             const void *opts, sparse_precond_fn precond,
                                             const void *precond_ctx,
                                             sparse_iter_result_t *result) {
    return sparse_solve_gmres(A, b, x, (const sparse_gmres_opts_t *)opts, precond, precond_ctx,
                              result);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Block GMRES (multiple RHS)
 * ═══════════════════════════════════════════════════════════════════════ */

sparse_err_t sparse_gmres_solve_block(const SparseMatrix *A, const double *B, idx_t nrhs, double *X,
                                      const sparse_gmres_opts_t *opts, sparse_precond_fn precond,
                                      const void *precond_ctx, sparse_iter_result_t *result) {
    s85_iter_result_reset(result);

    if (!A || !B || !X)
        return SPARSE_ERR_NULL;
    if (nrhs < 0)
        return SPARSE_ERR_BADARG;
    if (nrhs == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }
    if (sparse_rows(A) != sparse_cols(A))
        return SPARSE_ERR_SHAPE;

    idx_t n = sparse_rows(A);

    /* Overflow guard for per-column offset computation */
    if (n > 0 && (size_t)nrhs > SIZE_MAX / (size_t)n)
        return SPARSE_ERR_ALLOC;
    return solve_block_independent_columns(A, B, nrhs, X, n, opts, precond, precond_ctx, result,
                                           solve_block_gmres_column);
}

typedef struct {
    sparse_precond_fn callback;
    const void *context;
    sparse_err_t failure;
} minres_block_precond_state_t;

static sparse_err_t minres_block_preconditioner(const void *ctx, idx_t n, const double *r,
                                                double *z) {
    minres_block_precond_state_t *state = (minres_block_precond_state_t *)ctx;
    sparse_err_t err = state->callback(state->context, n, r, z);
    if (err != SPARSE_OK)
        state->failure = err;
    return err;
}

static sparse_err_t solve_block_minres_columns(const SparseMatrix *A, const double *B, idx_t nrhs,
                                               double *X, idx_t n, const sparse_iter_opts_t *opts,
                                               sparse_precond_fn precond, const void *precond_ctx,
                                               sparse_iter_result_t *result) {
    idx_t max_iters = 0;
    double max_residual = 0.0;
    int all_converged = 1;
    int any_stagnated = 0;
    int any_breakdown = 0;
    idx_t history_count = 0;

    for (idx_t k = 0; k < nrhs; k++) {
        size_t off = (size_t)n * (size_t)k;
        sparse_iter_opts_t column_opts = *opts;
        if (opts->residual_history && history_count < opts->residual_history_len) {
            column_opts.residual_history = &opts->residual_history[history_count];
            column_opts.residual_history_len = opts->residual_history_len - history_count;
        } else {
            column_opts.residual_history = NULL;
            column_opts.residual_history_len = 0;
        }

        sparse_iter_result_t column = {0};
        minres_block_precond_state_t precond_state = {
            .callback = precond, .context = precond_ctx, .failure = SPARSE_OK};
        sparse_err_t err = sparse_solve_minres(A, &B[off], &X[off], &column_opts,
                                               precond ? minres_block_preconditioner : NULL,
                                               precond ? &precond_state : NULL, &column);
        history_count += column.residual_history_count;
        if (column.iterations > max_iters)
            max_iters = column.iterations;
        if (column.stagnated)
            any_stagnated = 1;
        if (column.breakdown)
            any_breakdown = 1;

        if (err == SPARSE_ERR_NUMERIC) {
            s229_iter_terminal_result(result, max_iters, NAN, 0, any_stagnated, any_breakdown,
                                      history_count);
            return err;
        }
        if (precond_state.failure != SPARSE_OK ||
            (err != SPARSE_OK && err != SPARSE_ERR_NOT_CONVERGED)) {
            s229_iter_terminal_result(result, max_iters, column.residual_norm, 0, any_stagnated,
                                      any_breakdown, history_count);
            return err;
        }

        if (!column.converged)
            all_converged = 0;
        if (column.residual_norm > max_residual)
            max_residual = column.residual_norm;
    }

    s229_iter_terminal_result(result, max_iters, max_residual, all_converged, any_stagnated,
                              any_breakdown, history_count);
    return all_converged ? SPARSE_OK : SPARSE_ERR_NOT_CONVERGED;
}

sparse_err_t sparse_minres_solve_block(const SparseMatrix *A, const double *B, idx_t nrhs,
                                       double *X, const sparse_iter_opts_t *opts,
                                       sparse_precond_fn precond, const void *precond_ctx,
                                       sparse_iter_result_t *result) {
    s85_iter_result_reset(result);

    if (!A || !B || !X)
        return SPARSE_ERR_NULL;
    if (nrhs < 0)
        return SPARSE_ERR_BADARG;
    if (A->rows != A->cols)
        return SPARSE_ERR_SHAPE;

    idx_t n = A->rows;

    const sparse_iter_opts_t *o = opts ? opts : s85_iter_cg_defaults();
    if (o->max_iter < 0 || !isfinite(o->tol) || o->tol < 0.0)
        return SPARSE_ERR_BADARG;

    /* Validate every conversion and product before scanning B/X or forming offsets. */
    size_t n_size = 0;
    size_t nrhs_size = 0;
    size_t element_count = 0;
    size_t byte_count = 0;
    if (sparse_idx_to_size_checked(n, &n_size) || sparse_idx_to_size_checked(nrhs, &nrhs_size) ||
        sparse_size_mul_overflow(n_size, nrhs_size, &element_count) ||
        sparse_count_bytes_overflow(element_count, sizeof(*B), &byte_count))
        return SPARSE_ERR_ALLOC;
    (void)byte_count;

    if (nrhs == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }

    if (n == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }
    for (idx_t k = 0; k < nrhs; k++) {
        size_t off = n_size * (size_t)k;
        if (!s217_iter_vector_finite(&B[off], n) || !s217_iter_vector_finite(&X[off], n))
            return SPARSE_ERR_BADARG;
    }

    return solve_block_minres_columns(A, B, nrhs, X, n, o, precond, precond_ctx, result);
}

static sparse_err_t solve_block_bicgstab_column(const SparseMatrix *A, const double *b, double *x,
                                                const void *opts, sparse_precond_fn precond,
                                                const void *precond_ctx,
                                                sparse_iter_result_t *result) {
    return sparse_solve_bicgstab(A, b, x, (const sparse_iter_opts_t *)opts, precond, precond_ctx,
                                 result);
}

/* ═══════════════════════════════════════════════════════════════════════
 * Block BiCGSTAB — per-column independent solves
 * ═══════════════════════════════════════════════════════════════════════ */

sparse_err_t sparse_bicgstab_solve_block(const SparseMatrix *A, const double *B, idx_t nrhs,
                                         double *X, const sparse_iter_opts_t *opts,
                                         sparse_precond_fn precond, const void *precond_ctx,
                                         sparse_iter_result_t *result) {
    s85_iter_result_reset(result);

    if (!A || !B || !X)
        return SPARSE_ERR_NULL;
    if (nrhs < 0)
        return SPARSE_ERR_BADARG;
    if (nrhs == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }
    if (sparse_rows(A) != sparse_cols(A))
        return SPARSE_ERR_SHAPE;

    idx_t n = sparse_rows(A);

    if (n > 0 && (size_t)nrhs > SIZE_MAX / (size_t)n)
        return SPARSE_ERR_ALLOC;

    if (n == 0) {
        s85_iter_result_mark_converged(result);
        return SPARSE_OK;
    }
    return solve_block_independent_columns(A, B, nrhs, X, n, opts, precond, precond_ctx, result,
                                           solve_block_bicgstab_column);
}
