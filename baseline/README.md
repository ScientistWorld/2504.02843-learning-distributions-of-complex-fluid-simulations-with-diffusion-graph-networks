# Baseline

The baseline is the paper's deterministic multi-scale GNN (vanilla GNN)
checkpoint for `pOnEllipse`. It repeats its single prediction 200 times per
system. `scripts/baseline.sh` runs it (`scripts/reproduce.sh` runs it together
with DGN and LDGN), and the same method-agnostic evaluators score it.
