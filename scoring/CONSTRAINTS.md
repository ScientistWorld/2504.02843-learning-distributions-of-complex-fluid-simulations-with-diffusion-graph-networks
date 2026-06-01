# Constraints

- Use the named `pOnEllipseInDist`, `pOnEllipseLowRe`, `pOnEllipseHighRe`,
  `pOnEllipseThin`, `pOnEllipseThick`, and `pOnEllipseAoA10` files and
  preprocessing ranges for the corresponding benchmark experiments.
- Use the named `uvpAroundEllipseInDist` file and velocity-pressure
  preprocessing ranges for the EllipseFlow in-distribution benchmark.
- Do not evaluate by calling code in `method/`; write prediction artifacts and
  run `scripts/evaluate.sh`.
- Direct comparisons to the reproduced reference methods should use the same
  10-state training regime and reported sampling-step budget.
- Improvements that increase parameter count or iterative sampling steps must
  report those metrics so the resource trade-off is visible.
