# T4 measurements (Colab, Dec 19)

GPU: Tesla T4 (Colab), driver 580.82.07, PyTorch 2.1.0+cu121, NeuSight commit 6945927.
Measured with the authors' collect_label.py (25 runs, mean of fastest 5).

| Workload | First run (ms) | Cooled (ms) | Paper (ms) | Cooled vs paper |
|---|---|---|---|---|
| bert_large-inf-512-16 | 1469.5 | 1467.3 | 1485.2 | -1.2% |
| bert_large-inf-512-8  |  810.3 |  774.7 |  694.5 | +11.6% |
| gpt2_large-inf-1024-4 | 2700.7 | 2495.3 | 2505.2 | -0.4% |
| gpt2_large-inf-1024-8 | 5576.2 | 4751.5 | 4822.5 | -1.5% |
| opt_13-inf-2048-2     | 4742.1 | 4011.3 | 3889.7 | +3.1% |

## Observations
- First runs (one after another, GPU getting hot) were 8-22% slower than the paper on 4 of 5 workloads.
- OPT-1.3B reruns: 3797.5 ms (GPU started at 40 C) vs 4340.3 ms (started at 58 C) vs 4742.1 ms (first run, hot).
  Same workload varies by 25% depending on temperature.
- With the GPU cooled below 50 C before each workload, 4 of 5 match the paper within ~3%.
- GPU log during busy periods: clock averaged ~780 MHz (max 1590 MHz), power ~61 W of the 70 W limit.
  The T4 is power-limited under load and rarely runs at its top clock.
- Remaining gap: bert_large batch 8 (+11.6%). Shortest workload (~0.8 s), so fixed per-run CPU/launch
  costs matter more. Not yet confirmed.
- One power reading of 131 W is above the T4's 70 W limit: a reporting glitch, ignored.

## Open questions
- Does NeuSight's prediction (which uses spec-sheet peak FLOPS) match these measured times?
- Does the L4 (72 W card) show the same power limiting?
