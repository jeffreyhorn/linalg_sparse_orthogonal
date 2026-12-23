/* Scalar CG implementation owner. Shared handle/workspace lifetime, defaults,
 * result helpers, stagnation tracking and timing remain in their common owners.
 * Public declarations are unchanged in sparse_iterative.h. */
#include "sparse_iterative.h"
#include "sparse_iterative_internal.h"
#include "sparse_matrix_internal.h"
#include "sparse_vector.h"
#include <math.h>

sparse_err_t sparse_iter_handle_prepare_cg(sparse_iter_handle_t *handle, idx_t n) {
    if (!handle)
        return SPARSE_ERR_NULL;
    if (n < 1)
        return SPARSE_ERR_BADARG;
    sparse_iter_workspace_t *workspace = NULL;
    sparse_err_t err = s49_iter_handle_ensure(handle, &workspace);
    if (err != SPARSE_OK)
        return err;
    sparse_cg_workspace_view_t view;
    return sparse_iter_workspace_prepare_cg(workspace, n, &view);
}

sparse_err_t sparse_solve_cg_with_workspace_internal(const SparseMatrix *A, const double *b,
                                                     double *x, const sparse_iter_opts_t *opts,
                                                     sparse_precond_fn precond,
                                                     const void *precond_ctx,
                                                     sparse_iter_result_t *result,
                                                     sparse_iter_workspace_t *workspace) {
    s85_iter_result_reset(result);

    if (!A || !b || !x)
        return SPARSE_ERR_NULL;
    if (!workspace)
        return SPARSE_ERR_NULL;
    if (sparse_rows(A) != sparse_cols(A))
        return SPARSE_ERR_SHAPE;

    const sparse_iter_opts_t *o = opts ? opts : s85_iter_cg_defaults();
    if (!s229_iter_cg_opts_valid(o))
        return SPARSE_ERR_BADARG;
    idx_t n = sparse_rows(A);
    if (n > 0 && (!s217_iter_vector_finite(b, n) || !s217_iter_vector_finite(x, n)))
        return SPARSE_ERR_BADARG;
    double bnorm = 0.0;
    if (s85_iter_handle_trivial_system(n, b, x, result, &bnorm))
        return SPARSE_OK;
    if (!isfinite(bnorm)) {
        s217_iter_numeric_result(result, 0, 0);
        return SPARSE_ERR_NUMERIC;
    }

    sparse_cg_workspace_view_t cg_ws;
    if (sparse_iter_workspace_prepare_cg(workspace, n, &cg_ws) != SPARSE_OK)
        return SPARSE_ERR_ALLOC;
    double *r = cg_ws.r;
    double *z = cg_ws.z;
    double *p = cg_ws.p;
    double *Ap = cg_ws.Ap;

    stag_tracker_t stag;
    if (sparse_iter_stag_init(&stag, o->stagnation_window) != SPARSE_OK) {
        return SPARSE_ERR_ALLOC;
    }

    /* r_0 = b - A*x_0 */
    sparse_matvec(A, x, Ap); /* Ap = A*x_0 */
    for (idx_t i = 0; i < n; i++)
        r[i] = b[i] - Ap[i];

    double rnorm = vec_norm2(r, n);
    double rel_res = s217_iter_relative_residual(rnorm, bnorm);
    double rz = 0.0;

    idx_t completed = 0;
    int converged = 0;
    int stagnated = 0;
    int breakdown = 0;
    reshist_t rh = reshist_make(o->residual_history, o->residual_history_len);
    if (!isfinite(rel_res))
        goto cg_numeric_failure;
    if (o->max_iter > 0 && !(rel_res <= o->tol)) {
        if (precond) {
            sparse_err_t perr = precond(precond_ctx, n, r, z);
            if (perr != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                return perr;
            }
        } else {
            vec_copy(r, z, n);
        }
        vec_copy(z, p, n);
        rz = vec_dot(r, z, n);
        if (!isfinite(rz))
            goto cg_numeric_failure;
        if (rz < 0.0) {
            sparse_iter_stag_free(&stag);
            return SPARSE_ERR_BADARG;
        }
        if (rz <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            goto cg_final_verification;
        }
    }

    double cg_phase_start_s = o->progress_cb ? s29_iter_now_s() : 0.0;

    for (idx_t attempt = 0; attempt < o->max_iter; attempt++) {
        /* Check convergence */
        if (rel_res <= o->tol) {
            break;
        }

        /* Publish progress at the top of each iteration.  On
         * cancellation, return the latest iterate in x. */
        if (o->progress_cb) {
            sparse_progress_t pp = {
                .phase = "cg",
                .step = completed,
                .total = o->max_iter,
                .elapsed_s = s29_iter_now_s() - cg_phase_start_s,
            };
            if (o->progress_cb(&pp, o->progress_user) != 0) {
                s229_iter_terminal_result(result, completed, rel_res, 0, stagnated, breakdown,
                                          s229_iter_history_published_count(&rh));
                sparse_iter_stag_free(&stag);
                return SPARSE_ERR_CANCELLED;
            }
        }

        iter_report(o->callback, o->callback_ctx, o->verbose, "CG", completed, rel_res);

        /* Ap = A*p */
        sparse_matvec(A, p, Ap);

        /* alpha = (r^T * z) / (p^T * Ap) */
        double pAp = vec_dot(p, Ap, n);
        if (!isfinite(pAp))
            goto cg_numeric_failure;
        if (pAp <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            break;
        }
        double alpha = rz / pAp;
        if (!isfinite(alpha))
            goto cg_numeric_failure;

        /* x_{k+1} = x_k + alpha * p_k */
        vec_axpy(alpha, p, x, n);

        /* r_{k+1} = r_k - alpha * Ap */
        vec_axpy(-alpha, Ap, r, n);

        if (!s217_iter_vector_finite(x, n) || !s217_iter_vector_finite(r, n))
            goto cg_numeric_failure;
        completed++;
        rnorm = vec_norm2(r, n);
        rel_res = s217_iter_relative_residual(rnorm, bnorm);
        if (!isfinite(rel_res))
            goto cg_numeric_failure;

        /* Record post-update residual and check stagnation */
        reshist_record(&rh, rel_res);
        if (rel_res <= o->tol || completed == o->max_iter) {
            break;
        }
        sparse_iter_stag_record(&stag, rel_res);
        if (sparse_iter_stag_check(&stag)) {
            stagnated = 1;
            break;
        }

        /* Apply preconditioner: z_{k+1} = M^{-1}*r_{k+1} */
        if (precond) {
            sparse_err_t perr = precond(precond_ctx, n, r, z);
            if (perr != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                return perr;
            }
        } else {
            vec_copy(r, z, n);
        }

        /* beta = (r_{k+1}^T * z_{k+1}) / (r_k^T * z_k) */
        double rz_new = vec_dot(r, z, n);
        if (!isfinite(rz_new))
            goto cg_numeric_failure;
        if (rz_new < 0.0) {
            sparse_iter_stag_free(&stag);
            return SPARSE_ERR_BADARG;
        }
        if (rz_new <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            break;
        }
        double beta = rz_new / rz;
        if (!isfinite(beta))
            goto cg_numeric_failure;

        /* p_{k+1} = z_{k+1} + beta * p_k */
        for (idx_t i = 0; i < n; i++)
            p[i] = z[i] + beta * p[i];

        rz = rz_new;
    }

cg_final_verification:
    /* Verify the reported result against the actual system residual. */
    if (!s217_iter_vector_finite(x, n))
        goto cg_numeric_failure;
    sparse_matvec(A, x, Ap);
    for (idx_t i = 0; i < n; i++)
        r[i] = b[i] - Ap[i];
    rel_res = s217_iter_relative_residual(vec_norm2(r, n), bnorm);
    if (!isfinite(rel_res))
        goto cg_numeric_failure;
    converged = (rel_res <= o->tol);

    s229_iter_terminal_result(result, completed, rel_res, converged, stagnated, breakdown,
                              s229_iter_history_published_count(&rh));

    sparse_iter_stag_free(&stag);
    return converged ? SPARSE_OK : SPARSE_ERR_NOT_CONVERGED;

cg_numeric_failure:
    s217_iter_numeric_result(result, completed, s229_iter_history_published_count(&rh));
    sparse_iter_stag_free(&stag);
    return SPARSE_ERR_NUMERIC;
}

sparse_err_t sparse_solve_cg(const SparseMatrix *A, const double *b, double *x,
                             const sparse_iter_opts_t *opts, sparse_precond_fn precond,
                             const void *precond_ctx, sparse_iter_result_t *result) {
    sparse_iter_handle_t handle = {0};
    sparse_err_t err =
        sparse_solve_cg_with_handle(A, b, x, opts, precond, precond_ctx, result, &handle);
    sparse_iter_handle_free(&handle);
    return err;
}

sparse_err_t sparse_solve_cg_with_handle(const SparseMatrix *A, const double *b, double *x,
                                         const sparse_iter_opts_t *opts, sparse_precond_fn precond,
                                         const void *precond_ctx, sparse_iter_result_t *result,
                                         sparse_iter_handle_t *handle) {
    sparse_iter_workspace_t *workspace = NULL;
    sparse_err_t err = s49_iter_handle_ensure(handle, &workspace);
    if (err != SPARSE_OK)
        return err;
    return sparse_solve_cg_with_workspace_internal(A, b, x, opts, precond, precond_ctx, result,
                                                   workspace);
}

sparse_err_t sparse_solve_cg_mf(sparse_matvec_fn matvec, const void *matvec_ctx, idx_t n,
                                const double *b, double *x, const sparse_iter_opts_t *opts,
                                sparse_precond_fn precond, const void *precond_ctx,
                                sparse_iter_result_t *result) {
    s85_iter_result_reset(result);

    if (!matvec || !b || !x)
        return SPARSE_ERR_NULL;

    const sparse_iter_opts_t *o = opts ? opts : s85_iter_cg_defaults();
    if (!s229_iter_cg_opts_valid(o))
        return SPARSE_ERR_BADARG;
    if (n < 0)
        return SPARSE_ERR_BADARG;
    if (n > 0 && (!s217_iter_vector_finite(b, n) || !s217_iter_vector_finite(x, n)))
        return SPARSE_ERR_BADARG;
    double bnorm = 0.0;
    if (s85_iter_handle_trivial_system(n, b, x, result, &bnorm))
        return SPARSE_OK;
    if (!isfinite(bnorm)) {
        s217_iter_numeric_result(result, 0, 0);
        return SPARSE_ERR_NUMERIC;
    }

    sparse_iter_workspace_t workspace;
    sparse_cg_workspace_view_t cg_ws;
    sparse_iter_workspace_init(&workspace);
    if (sparse_iter_workspace_prepare_cg(&workspace, n, &cg_ws) != SPARSE_OK)
        return SPARSE_ERR_ALLOC;
    double *r = cg_ws.r;
    double *z = cg_ws.z;
    double *p = cg_ws.p;
    double *Ap = cg_ws.Ap;

    /* r_0 = b - A*x_0 */
    sparse_err_t merr = matvec(matvec_ctx, n, x, Ap);
    if (merr != SPARSE_OK) {
        sparse_iter_workspace_free(&workspace);
        return merr;
    }
    for (idx_t i = 0; i < n; i++)
        r[i] = b[i] - Ap[i];

    double rnorm = vec_norm2(r, n);
    double rel_res = s217_iter_relative_residual(rnorm, bnorm);
    double rz = 0.0;

    stag_tracker_t stag = {0};
    if (sparse_iter_stag_init(&stag, o->stagnation_window) != SPARSE_OK) {
        sparse_iter_workspace_free(&workspace);
        return SPARSE_ERR_ALLOC;
    }

    idx_t completed = 0;
    int converged = 0;
    int stagnated = 0;
    int breakdown = 0;
    reshist_t rh = reshist_make(o->residual_history, o->residual_history_len);
    if (!isfinite(rel_res))
        goto cg_mf_numeric_failure;
    if (o->max_iter > 0 && !(rel_res <= o->tol)) {
        if (precond) {
            sparse_err_t perr = precond(precond_ctx, n, r, z);
            if (perr != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return perr;
            }
        } else {
            vec_copy(r, z, n);
        }
        vec_copy(z, p, n);
        rz = vec_dot(r, z, n);
        if (!isfinite(rz))
            goto cg_mf_numeric_failure;
        if (rz < 0.0) {
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return SPARSE_ERR_BADARG;
        }
        if (rz <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            goto cg_mf_final_verification;
        }
    }

    double cg_mf_phase_start_s = o->progress_cb ? s29_iter_now_s() : 0.0;

    for (idx_t attempt = 0; attempt < o->max_iter; attempt++) {
        if (rel_res <= o->tol) {
            break;
        }

        if (o->progress_cb) {
            sparse_progress_t pp = {
                .phase = "cg",
                .step = completed,
                .total = o->max_iter,
                .elapsed_s = s29_iter_now_s() - cg_mf_phase_start_s,
            };
            if (o->progress_cb(&pp, o->progress_user) != 0) {
                s229_iter_terminal_result(result, completed, rel_res, 0, stagnated, breakdown,
                                          s229_iter_history_published_count(&rh));
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return SPARSE_ERR_CANCELLED;
            }
        }

        iter_report(o->callback, o->callback_ctx, o->verbose, "CG", completed, rel_res);

        merr = matvec(matvec_ctx, n, p, Ap);
        if (merr != SPARSE_OK) {
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return merr;
        }

        double pAp = vec_dot(p, Ap, n);
        if (!isfinite(pAp))
            goto cg_mf_numeric_failure;
        if (pAp <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            break;
        }
        double alpha = rz / pAp;
        if (!isfinite(alpha))
            goto cg_mf_numeric_failure;

        vec_axpy(alpha, p, x, n);
        vec_axpy(-alpha, Ap, r, n);
        if (!s217_iter_vector_finite(x, n) || !s217_iter_vector_finite(r, n))
            goto cg_mf_numeric_failure;
        completed++;
        rnorm = vec_norm2(r, n);
        rel_res = s217_iter_relative_residual(rnorm, bnorm);
        if (!isfinite(rel_res))
            goto cg_mf_numeric_failure;

        reshist_record(&rh, rel_res);
        if (rel_res <= o->tol || completed == o->max_iter) {
            break;
        }
        sparse_iter_stag_record(&stag, rel_res);
        if (sparse_iter_stag_check(&stag)) {
            stagnated = 1;
            break;
        }

        if (precond) {
            sparse_err_t perr = precond(precond_ctx, n, r, z);
            if (perr != SPARSE_OK) {
                sparse_iter_stag_free(&stag);
                sparse_iter_workspace_free(&workspace);
                return perr;
            }
        } else {
            vec_copy(r, z, n);
        }

        double rz_new = vec_dot(r, z, n);
        if (!isfinite(rz_new))
            goto cg_mf_numeric_failure;
        if (rz_new < 0.0) {
            sparse_iter_stag_free(&stag);
            sparse_iter_workspace_free(&workspace);
            return SPARSE_ERR_BADARG;
        }
        if (rz_new <= sparse_rel_tol(0, DROP_TOL)) {
            breakdown = 1;
            break;
        }
        double beta = rz_new / rz;
        if (!isfinite(beta))
            goto cg_mf_numeric_failure;

        for (idx_t i = 0; i < n; i++)
            p[i] = z[i] + beta * p[i];

        rz = rz_new;
    }

cg_mf_final_verification:
    if (!s217_iter_vector_finite(x, n))
        goto cg_mf_numeric_failure;
    merr = matvec(matvec_ctx, n, x, Ap);
    if (merr != SPARSE_OK) {
        sparse_iter_stag_free(&stag);
        sparse_iter_workspace_free(&workspace);
        return merr;
    }
    for (idx_t i = 0; i < n; i++)
        r[i] = b[i] - Ap[i];
    rel_res = s217_iter_relative_residual(vec_norm2(r, n), bnorm);
    if (!isfinite(rel_res))
        goto cg_mf_numeric_failure;
    converged = (rel_res <= o->tol);

    s229_iter_terminal_result(result, completed, rel_res, converged, stagnated, breakdown,
                              s229_iter_history_published_count(&rh));

    sparse_iter_stag_free(&stag);
    sparse_iter_workspace_free(&workspace);
    return converged ? SPARSE_OK : SPARSE_ERR_NOT_CONVERGED;

cg_mf_numeric_failure:
    s217_iter_numeric_result(result, completed, s229_iter_history_published_count(&rh));
    sparse_iter_stag_free(&stag);
    sparse_iter_workspace_free(&workspace);
    return SPARSE_ERR_NUMERIC;
}
