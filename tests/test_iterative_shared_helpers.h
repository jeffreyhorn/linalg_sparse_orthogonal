#ifndef TEST_ITERATIVE_SHARED_HELPERS_H
#define TEST_ITERATIVE_SHARED_HELPERS_H

/* Common fixture construction/callback support; no test registrations. */
typedef double (*iter_exact_rhs_value_fn)(idx_t i, const void *ctx);

typedef struct {
    double *diag_inv; /* 1/A(i,i) for each i */
    idx_t n;
} diag_precond_t;

typedef struct {
    idx_t n;
    double *diag;
} diag_op_t;

static inline SparseMatrix *build_spd_tridiag(idx_t n, double diag_val, double offdiag_val) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < n; i++) {
        sparse_insert(A, i, i, diag_val);
        if (i > 0)
            sparse_insert(A, i, i - 1, offdiag_val);
        if (i < n - 1)
            sparse_insert(A, i, i + 1, offdiag_val);
    }
    return A;
}

static inline SparseMatrix *build_identity(idx_t n) {
    SparseMatrix *A = sparse_create(n, n);
    if (!A)
        return NULL;
    for (idx_t i = 0; i < n; i++)
        sparse_insert(A, i, i, 1.0);
    return A;
}

static inline void compute_rhs(const SparseMatrix *A, const double *x_exact, double *b) {
    sparse_matvec(A, x_exact, b);
}

static inline double iter_exact_rhs_sequential(idx_t i, const void *ctx) {
    (void)ctx;
    return (double)(i + 1);
}

static inline double iter_exact_rhs_sin_scale(idx_t i, const void *ctx) {
    const double *scale = (const double *)ctx;
    return sin((double)(i + 1) * *scale);
}

static inline int make_iterative_exact_rhs(const SparseMatrix *A, idx_t n,
                                           iter_exact_rhs_value_fn value_fn, const void *ctx,
                                           double **x_exact_out, double **b_out) {
    if (!A || n < 0 || !value_fn || !x_exact_out || !b_out)
        return 0;

    *x_exact_out = NULL;
    *b_out = NULL;

    if ((uintmax_t)n > SIZE_MAX / sizeof(double))
        return 0;

    double *x_exact = malloc((size_t)n * sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    if (!x_exact || !b) {
        free(x_exact);
        free(b);
        return 0;
    }

    for (idx_t i = 0; i < n; i++)
        x_exact[i] = value_fn(i, ctx);
    compute_rhs(A, x_exact, b);

    *x_exact_out = x_exact;
    *b_out = b;
    return 1;
}

static inline int require_iterative_exact_rhs(const SparseMatrix *A, idx_t n,
                                              iter_exact_rhs_value_fn value_fn, const void *ctx,
                                              double **x_exact_out, double **b_out) {
    if (make_iterative_exact_rhs(A, n, value_fn, ctx, x_exact_out, b_out))
        return 1;

    TF_FAIL_("%s", "failed to allocate iterative exact-RHS fixture");
    return 0;
}

static inline void fill_sequential_rhs(double *b, idx_t n) {
    for (idx_t i = 0; i < n; i++)
        b[i] = (double)(i + 1);
}

static inline sparse_err_t diag_precond_apply(const void *ctx, idx_t n, const double *r,
                                              double *z) {
    const diag_precond_t *pc = (const diag_precond_t *)ctx;
    (void)n;
    for (idx_t i = 0; i < pc->n; i++)
        z[i] = pc->diag_inv[i] * r[i];
    return SPARSE_OK;
}

static inline sparse_err_t sparse_matvec_cb(const void *ctx, idx_t n, const double *x, double *y) {
    const SparseMatrix *A = (const SparseMatrix *)ctx;
    (void)n;
    return sparse_matvec(A, x, y);
}

static inline sparse_err_t diag_matvec(const void *ctx, idx_t n, const double *x, double *y) {
    const diag_op_t *op = (const diag_op_t *)ctx;
    (void)n;
    for (idx_t i = 0; i < op->n; i++)
        y[i] = op->diag[i] * x[i];
    return SPARSE_OK;
}

#endif
