# Tiny Simulation Example

This example runs a very small end-to-end smoke workflow on a compact
stepping-stone simulation. It is intended for repository validation rather than
for reproducing paper-scale results.

What it does:
- generates a small truth tree sequence
- preprocesses observed variants
- computes `GRM` and `GRM_LD`
- computes `eGRM` and `TSPK` from the truth tree sequence
- builds a label TSV from the truth tree sequence
- evaluates the resulting kernels with PCA, SI, and KNN

Main entry point:
- `run_tiny_pipeline.sh`

Default environment:
- `arg-ts`
