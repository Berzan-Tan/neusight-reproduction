# neusight-reproduction
The repository used to reproduce the paper: Forecasting GPU Performance for Deep Learning Training and Inference. The work is not my own, please check: https://github.com/scai-tech/NeuSight

## Check: my predictions vs the authors' published predictions

I reran NeuSight from scratch (new output folder, so every operator graph was rebuilt rather than
reused from the authors' files) for all 34 workloads for which the authors published a prediction
on the GPUs used here (T4, L4, A100 80GB PCIe, A100 40GB PCIe).

- 33 of 34 match the authors' predictions to within 0.01 ms.
- 1 differs by 0.015 ms out of 1470 ms (0.001%): Switch Transformer training, batch 2,
  A100 80GB PCIe. Switch Transformer is the only model NeuSight traces in full (all layers)
  instead of tracing one layer and multiplying, so floating-point rounding has the most room
  to accumulate there.

Full list: `predictions/check_vs_authors.csv`.
