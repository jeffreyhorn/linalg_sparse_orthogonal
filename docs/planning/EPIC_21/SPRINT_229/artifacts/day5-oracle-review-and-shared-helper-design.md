# Day 5 Oracle Review and Shared-Helper Design

## Decision

The CG oracle is accepted as the repair authority for Sprint 229. The review found no circular expected-value dependency on a production CG entry point. Four review gaps were closed before accepting it:

1. Valid-run result structs are now seeded with stale, contradictory values so a solver that fails to initialize terminal fields is rejected.
2. Callback and progress timing have a dedicated matcher; changing either zero-based event index makes the mutation proof fail.
3. Block aggregation has an independent frozen observation matcher; changing completed steps, breakdown aggregation, maximum residual, or callback presence is rejected without asking the current block implementation for the expected record.
4. Finite/nonnegative tolerance validation is now executable on assembled, matrix-free, and block CG before operator or preconditioner work.

## Independence review

| Review question | Finding | Disposition |
| --- | --- | --- |
| Are expected solutions obtained from production CG? | No. Small systems use hand-derived vectors, exact diagonal structure, or frozen dense constants. | Accepted. |
| Are true residuals recomputed independently? | Yes. The assembled oracle uses a separate long-double dense accumulation. Extreme-scale cases use exact powers of two. | Accepted. |
| Are expected iteration counts learned from observed output? | No. Counts follow the number of analytically required solution/residual updates. | Accepted. |
| Can a production callback trace define its own expected sequence? | No. Expected zero-based indices and totals are fixture constants. | Accepted after adding the trace matcher. |
| Are tolerances meaningful and stable? | Yes. Exact cases use hexadecimal power-of-two thresholds; general comparisons use a documented `1e-12` absolute bound on normalized residuals. | Accepted. |
| Is random behavior involved? | No. The corpus has no random seeds or generated numerical expectations. | Accepted. |
| Are assertions qualified by return status? | Yes. Strong numerical fields are required only for success, not-convergence, and selected numeric failures. Hard errors retain only code, ownership, call-suppression, and safety checks. | Accepted. |
| Are failures diagnosable? | Yes. Each fixture and mutation is a named test, and the two focused binaries separate scalar/matrix-free from block ownership. | Accepted. |

## Mutation evidence

The executable mutation checks now reject all representative classes requested by the plan:

| Mutation class | Rejected evidence |
| --- | --- |
| Convergence ordering | An extra preconditioner invocation after tolerance-qualified convergence changes the counted trace. |
| Completed-step accounting | Incrementing the expected one-step result to two fails the assembled observation matcher. |
| Callback timing | Changing the callback or progress index from zero to one fails the trace matcher. |
| Result initialization | Poisoned `stagnated`, `breakdown`, count, and residual fields must be completely replaced on valid terminal paths; stale flag mutations fail the observation matcher. |
| Block aggregation | Changing partial-breakdown completed steps, aggregate breakdown, maximum residual, or callback count fails the independent block matcher. |

These checks are synthetic comparisons against frozen records. They do not require temporarily corrupting production code and therefore remain deterministic on every compiler.

## Shared-helper boundary

Day 5 introduced only three private helpers in `src/sparse_iterative_internal.h`:

- `s229_iter_cg_opts_valid` owns the identical finite/nonnegative tolerance and nonnegative-budget rule for assembled, matrix-free, and block CG.
- `s229_iter_history_published_count` owns capacity clamping for a scalar residual-history record.
- `s229_iter_terminal_result` owns complete publication of a normal terminal result.

The existing `s217_iter_relative_residual` remains the shared overflow-safe scaled-residual authority; no duplicate helper was added.

Completed-step accounting was deliberately not abstracted. Scalar assembled/reusable CG, scalar matrix-free CG, and shared-step block CG have different control-flow owners. Each must increment only at its successful update boundary, and forcing that policy through one helper would conceal rather than remove the semantic difference. Days 6–8 retain those surface-specific repairs.

## Initial repair

All CG surfaces now reject NaN and either infinity as `SPARSE_ERR_BADARG` before matrix-vector or preconditioner work. Normal assembled, matrix-free, and block result publication uses the same private terminal helper. This closes D4-09 without changing public ABI, ownership, allocation, callback, or other Krylov-family behavior.

The other Day 4 discrepancies remain intentionally open for their named repair days. In particular, negative preconditioned products, block active-state accounting, block aggregation, and block observability are not hidden inside the Day 5 helpers.
