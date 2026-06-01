# Constraints

- Use the same `pOnEllipseInDist` data files and preprocessing ranges as the
  benchmark unless reporting a separate experiment name.
- Do not evaluate by calling code in `method/`; write prediction artifacts and
  run `scripts/evaluate.sh`.
- Direct comparisons to `dgn` should use the same 10-state training regime and
  50 denoising steps.
- Improvements that increase parameter count or denoising steps must report
  those metrics so the resource trade-off is visible.
