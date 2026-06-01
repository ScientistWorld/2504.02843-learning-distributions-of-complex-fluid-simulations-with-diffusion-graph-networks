# Constraints

- Use the named `pOnEllipseInDist`, `pOnEllipseLowRe`, `pOnEllipseHighRe`,
  `pOnEllipseThin`, `pOnEllipseThick`, and `pOnEllipseAoA10` files and
  preprocessing ranges for the corresponding benchmark experiments.
- Do not evaluate by calling code in `method/`; write prediction artifacts and
  run `scripts/evaluate.sh`.
- Direct comparisons to `dgn` should use the same 10-state training regime and
  50 denoising steps.
- Improvements that increase parameter count or denoising steps must report
  those metrics so the resource trade-off is visible.
