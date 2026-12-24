# Reproducing NeuSight: Forecasting GPU Performance for Deep Learning Training and Inference

CENG526 (High-Performance AI) reproduction project.

**Paper:** Seonho Lee, Amar Phanishayee, Divya Mahajan. *Forecasting GPU Performance for Deep Learning Training and Inference.* ASPLOS '25. https://doi.org/10.1145/3669940.3707265
**Authors' code:** https://github.com/sitar-lab/NeuSight (now redirects to `scai-tech/NeuSight`), commit `6945927d9afcca2b9daf021f8395e53edc5b4eef`, MIT licence. A copy is in [`NeuSight/`](NeuSight/), unmodified.

## Summary

NeuSight predicts how long a deep-learning model takes to run on a GPU, including GPUs it was never trained on. It splits each kernel into tiles and waves, bounds it with a roofline, and uses small MLPs (one per operator type) to predict how far below the roofline the kernel actually runs. It then adds up the kernels of one transformer layer and multiplies by the number of layers. Its MLPs are trained on kernel measurements from five GPUs (P4, P100, V100, T4, A100 40 GB PCIe); the L4, H100 and A100 80 GB are GPUs it has not seen.

I reproduced the paper's single-GPU results on seven GPUs, and all 11 measured four-GPU results of its Table 8:

| GPU | Workloads | Measured on |
|---|---|---|
| Tesla T4 | 5 inference | Google Colab |
| NVIDIA L4 | 7 inference + 3 training | Google Colab |
| A100 80 GB | 10 training | Google Colab (SXM card; the paper's is PCIe) |
| A100 40 GB | 12 inference | Google Colab (SXM card; the paper's is PCIe) |
| H100 80 GB HBM3 | 12 inference + 10 training | Vast.ai (same SXM card as the paper) |
| Tesla V100 32 GB | 10 inference + 3 training | Vast.ai (SXM2 card limited to 250 W; the paper's is PCIe, also 250 W) |
| Tesla P100 16 GB | 5 inference | Vast.ai (same PCIe card as the paper, but limited to 175 W; the paper's: 250 W) |
| Tesla P100 12 GB | the same 5 inference | Vast.ai (other version of the P100, with less bandwidth and L2, limited to 160 W) |
| 4× A100 40 GB in one machine | 3 training (data, tensor and pipeline parallel) | Vast.ai (SXM cards with NVLink, as in the paper) |
| 4× H100 80 GB HBM3 in one machine | 8 training (data, tensor and pipeline parallel) | Vast.ai (SXM cards with NVLink, but the clock was locked at 1,830 MHz) |

For each workload I (1) measured the real latency with the authors' measurement script and (2) ran NeuSight's prediction from scratch, then compared the prediction with both the paper's measurements and mine.

**Main results**

- **On the same GPU as the authors, the measurements reproduce.** On the H100 (the same SXM card as in the paper), my 22 measurements are within 0.9% of the paper's on average, and within 3.3% at most. On the V100 (an SXM2 card, but limited to the same 250 W as the paper's PCIe card), my 13 measurements are within 1.3% on average.
- **NeuSight's predictions reproduce.** My predictions match the authors' published predictions for all 77 workloads they published on these GPUs: 76 to within 0.01 ms, one within 0.001% ([details](#check-my-predictions-vs-the-authors-published-predictions)).
- **The four-GPU results reproduce too.** On four A100s my times are within 0.4% of the paper's in all three modes. On four H100s they are 3–7% slower, because the clock of the rented cards was locked at 1,830 instead of 1,980 MHz. Over all 11 runs NeuSight's mean error is 6.0% against my measurements and 7.7% against the paper's, which is the number the paper reports ([details](#four-gpus-training-table-8-of-the-paper)).
- **NeuSight is about as accurate against my measurements as against the paper's** on the T4, L4, H100 and P100 16 GB (mean error 13.5%, 10.1%, 6.5% and 5.8% against mine; 18.5%, 12.4%, 6.3% and 7.1% against the paper's). The largest errors are the same against both sets of measurements, so they come from NeuSight, not from the measurements.
- **NeuSight cannot see power limits.** The A100s Colab gave me are SXM cards (400 W), the paper's are PCIe (250–300 W). NeuSight's GPU description has no power field, so it predicts almost the same time for both, while the SXM cards measured 2–20% faster, and its error roughly doubles on them (6.5–7.6% → 12.5–16.2%). The V100 shows the reverse: my SXM2 card's description lists a higher clock, so NeuSight predicts it 6–9% faster, but under the same 250 W limit as the paper's card it ran just as fast. My P100 16 GB is the same card as the paper's but limited to 175 W instead of 250 W, and it measured 8.3% slower on average.
- **On a P100 version it was not trained on, NeuSight fails.** I measured two P100s with the same script: the 16 GB card, which is in NeuSight's training data, and the 12 GB version, with 25% less bandwidth. In reality the 12 GB card was 8–28% slower (14.5% on average); NeuSight predicted it 34–83% slower (70.8% on average). Its mean error is 5.8% on the 16 GB card and 47% on the 12 GB card. A second run on two 12 GB cards gave the same times within 0.3% on average and the same 47% error. Changing one value at a time in the description file shows that the bandwidth alone causes the jump ([details](#sensitivity-test-p100-description-file)), and tracing the prediction shows that it comes from the neural network, not from the tiles or the roofline ([details](#extra-checks)).
- **Heat matters on the T4, not on the other GPUs I checked.** Run back to back, the T4 measured up to 22% slower than the paper; with the GPU cooled below 50 °C before each workload, 4 of 5 workloads matched the paper within about 3%. On the L4 and A100 the cooled and back-to-back runs agree within 1–2%.

## Environment

| | |
|---|---|
| Python | 3.10.22 (installed with `uv` in a separate virtual environment) |
| PyTorch | 2.1.0+cu121 |
| transformers | 4.38.1 |
| numpy | 1.26.4 (`numpy<2`) |
| NeuSight | commit `6945927d9afcca2b9daf021f8395e53edc5b4eef`, installed with `pip install -e` |

| GPU (as reported by `nvidia-smi`) | Platform | Driver | Power limit |
|---|---|---|---|
| Tesla T4 | Google Colab Pro | 580.82.07 | 70 W |
| NVIDIA L4 | Google Colab Pro | 580.82.07* | 72 W |
| NVIDIA A100-SXM4-80GB | Google Colab Pro | 580.82.07* | 400 W |
| NVIDIA A100-SXM4-40GB | Google Colab Pro | 580.82.07* | 400 W |
| NVIDIA H100 80GB HBM3 | Vast.ai (on-demand) | 595.112.13 | 700 W |
| Tesla V100-SXM2-32GB | Vast.ai (on-demand) | 580.159.03 | 250 W |
| Tesla P100-PCIE-16GB | Vast.ai (on-demand; only GPU 0 used) | 550.163.01 | 175 W |
| Tesla P100-PCIE-12GB | Vast.ai (on-demand, 2× P100 machine; only GPU 0 used) | 580.178.04 | 160 W |
| Tesla P100-PCIE-12GB, second run | Vast.ai (on-demand, 4× P100 machine; GPU 0 and GPU 1 used, one after the other) | 580.178.04 | 160 W |
| 4× NVIDIA A100-SXM4-40GB (NVLink: `NV12` between all GPUs) | Vast.ai (on-demand) | 595.71.05 | 400 W |
| 4× NVIDIA H100 80GB HBM3 (NVLink: `NV6` between all GPUs) | Vast.ai (on-demand) | 610.57.04 | 700 W, clock locked at 1,830 MHz |

\* Not recorded during the runs; checked on Dec 21 on new Colab runtimes of the same type (L4, A100 80 GB). The T4 runtime on Dec 19 used the same driver.

Predictions run on the CPU: on Colab (a CPU runtime with High-RAM, 50 GB, and later the L4 runtime) for the T4, L4, A100 and H100, and on the Vast.ai machines for the V100, the P100 and the four-GPU runs. NeuSight builds the model's operator graph on the CPU, and Switch Transformer needs over 20 GB of memory for that.

Extra software for the four-GPU runs (everything else as above):

| | |
|---|---|
| accelerate | 1.0.0 |
| Megatron-LM | branch `core_r0.5.0`, commit `0acc240e` |
| NVIDIA Apex | commit `6102d2c3`, compiled with CUDA 12.1.105 and GCC 11 |
| torchvision | 0.16.0 |
| TransformerEngine | not installed; replaced by an empty placeholder ([why](#differences-from-the-authors-scripts)) |

## Repository layout

```
NeuSight/                 authors' code, unmodified (MIT licence)
results/<GPU>/            my measurements, GPUs run back to back (authors' method)
results/<GPU>_cooled/     my measurements, GPU cooled below 50 °C before each workload
results/NVIDIA_L4_train/  my L4 training measurements (run separately from L4 inference)
results/Tesla_P100-PCIE-12GB_run2/   second P100 12 GB run, on two cards (gpu0, gpu1)
results/NVIDIA_A100-SXM4-40GB_x4/    four-GPU runs on 4x A100: times, logs, predictions, comparison_4gpu.csv
results/NVIDIA_H100_80GB_HBM3_x4/    four-GPU runs on 4x H100: the same, and clock_check/ (clock under full load)
  <GPU>/<workload>.json   end-to-end latency (e2e_latency, fw_latency, bwall_latency)
  <GPU>/<workload>.csv    operator trace from the measurement
  logs/                   output of each run
  gpu_during_run.csv      nvidia-smi log (clock, power, temperature) every second
  gpu_info.csv / .txt     GPU, driver, power limit (T4, H100, V100, P100; the Vast.ai files also list CPU and package versions)
predictions/              my NeuSight predictions
  prediction/<GPU>/neusight/<workload>.json|csv
  opgraph_raw/, opgraph/  operator graphs NeuSight built (rebuilt from scratch)
  comparison.csv          every prediction next to the paper's and my measurements
  check_vs_authors.csv    my predictions vs the authors' published predictions
predictions_ablation/     P100 description-file test (one value changed at a time)
device_configs/           GPU description files I added (A100-SXM4-80GB, V100-SXM2-32GB, P100-PCIE-12GB)
notes/                    working notes (T4)
extra_checks.py           looks inside single predictions (see Extra checks); output in results/extra_checks/
NeuSight_reproduction.ipynb   Colab notebook: T4, L4, A100 runs; predictions for T4, L4, A100, H100
notebooks/H100_vastai.ipynb   Vast.ai notebook: H100 runs
notebooks/V100_vastai.ipynb   Vast.ai notebook: V100 runs and V100 predictions
notebooks/P100_vastai.ipynb   Vast.ai notebook: P100 12 GB runs, P100 predictions and the description-file test
notebooks/P100_16GB_vastai.ipynb   Vast.ai notebook: P100 16 GB runs and the comparison with the 12 GB card
notebooks/P100_12GB_run2_vastai.ipynb   Vast.ai notebook: second P100 12 GB run
notebooks/4xA100.ipynb        Vast.ai notebook: four-GPU runs on 4x A100
notebooks/4xH100.ipynb        Vast.ai notebook: four-GPU runs on 4x H100
```

Workloads are named `<model>-<mode>-<sequence length>-<batch size>`, e.g. `bert_large-inf-512-8`. Four-GPU runs have a suffix: `dp4` (data parallel), `tp4` (tensor parallel) or `pp4_1` (pipeline parallel, one micro-batch).

## How to reproduce

**1. Environment** (same on Colab and Vast.ai):

```bash
pip install uv
uv python install 3.10
uv venv -p 3.10 /content/venv
uv pip install -p /content/venv/bin/python torch==2.1.0 transformers==4.38.1 "numpy<2" pandas scipy tqdm tensorboard
git clone https://github.com/sitar-lab/NeuSight.git
uv pip install -p /content/venv/bin/python --no-deps -e NeuSight
```

NeuSight must be installed in editable mode (`-e`): its subfolders have no `__init__.py`, so a normal install leaves them out.

**2. Measure one workload** with the authors' script, from `NeuSight/scripts/asplos`:

```bash
/content/venv/bin/python collect_label.py \
  --model_config_path data/DLmodel_configs/bert_large.json \
  --mode inf --batch_size 8 --seqlen 512 \
  --result_dir /content/label --overwrite True
```

The script runs the model 25 times and reports the mean of the 5 fastest runs (forward and backward separately for training). The notebooks loop over all workloads in the order of the authors' `run_label_nvidia.py`, log `nvidia-smi` every second, and for the cooled set wait until the GPU is at or below 50 °C (at most 5 minutes) before each workload.

**3. Predict one workload** with the authors' trained predictor, from `NeuSight/scripts/asplos`:

```bash
/content/venv/bin/python ../pred.py --predictor_name neusight \
  --predictor_path ./data/predictor/MLP_WAVE \
  --device_config_path ./data/device_configs/Tesla_T4.json \
  --model_config_path ./data/DLmodel_configs/bert_large.json \
  --sequence_length 512 --batch_size 8 --execution_type inf \
  --tile_dataset_dir ./data/dataset/train --result_dir /content/pred
```

Writing to a new `--result_dir` makes NeuSight rebuild every operator graph instead of reusing the authors' saved ones.

**4. Four GPUs.** Cell 2 of [`notebooks/4xA100.ipynb`](notebooks/4xA100.ipynb) or [`notebooks/4xH100.ipynb`](notebooks/4xH100.ipynb) installs the extra software. The two notebooks differ in the GPU type that Apex is compiled for. One measurement, from `NeuSight/scripts/asplos` (tensor parallel; for data parallel set all degrees to 1 except `--dp_degree 4`, for pipeline parallel use `--megatron_lm_pp_degree 4` and `--pp_degree 4`):

```bash
accelerate launch --multi_gpu --use_megatron_lm --num_processes=4 --num_machines=1 \
  --mixed_precision=no --dynamo_backend=no --megatron_lm_gradient_clipping 1.0 \
  --megatron_lm_tp_degree 4 --megatron_lm_pp_degree 1 --megatron_lm_num_micro_batches 1 \
  --megatron_lm_sequence_parallelism false --megatron_lm_recompute_activations false \
  --megatron_lm_use_distributed_optimizer false ./collect_label_distributed.py \
  --model_config_path data/DLmodel_configs/gpt2_large.json --dp_degree 1 --tp_degree 4 --pp_degree 1 \
  --pp_num_microbatch 1 --global_batch_size 4 --seqlen 1024 --result_dir /workspace/mgpu/label --use_profiler False
```

The notebooks also set `PATH`, `CUDA_HOME` and `PYTHONPATH` (for the TransformerEngine placeholder) before this command. The script runs 50 training steps and reports the mean of the 10 fastest. For the prediction, add `--options dp4`, `tp4` or `pp4_1` to the command in step 3, and **predict the single-GPU workload with the per-GPU batch size first** (for example `gpt2_large`, training, batch size 1, before batch size 4 with `dp4`). See [observation 13](#observations) for the reason.

### Differences from the authors' scripts

- I called `collect_label.py` and `pred.py` directly instead of the authors' wrappers (`run_label_nvidia.py`, `run_pred_nvidia_neusight.py`). The wrappers call the system `python3` (not the environment above), expect the repo in `~/NeuSight`, write into the repo's `label/` folder (overwriting the paper's measurements), and assign GPUs round-robin, which fails on a CPU-only machine. The commands they run are the same.
- Two files in the authors' `label/` folders don't belong to any workload their scripts run, so I skipped them: `NVIDIA_L4/switch4-inf-512-1.json` (there is no `switch4` model config) and `NVIDIA_A100-PCIE-40GB/switchxl4-inf-2048-*.json`.
- The authors' `run_label_nvidia.py` also runs `gpt3_xl-train-2048-2` and `gpt3_27-train-2048-2`, and the authors published predictions for them, but their `label/` folders contain no measurement of these two workloads on any GPU. With nothing to compare against, I did not run them. A likely reason, which I have not checked, is that they run out of memory in FP32 training even on 80 GB cards.
- For my A100-SXM4-80GB I wrote a GPU description file ([`device_configs/NVIDIA_A100-SXM4-80GB.json`](device_configs/NVIDIA_A100-SXM4-80GB.json)) from NVIDIA's specifications. It is identical to the authors' A100 80 GB PCIe file except for memory bandwidth (2039 vs 1935 GB/s). For my V100-SXM2-32GB I wrote [`device_configs/Tesla_V100-SXM2-32GB.json`](device_configs/Tesla_V100-SXM2-32GB.json): identical to the authors' V100 PCIe file except for the maximum clock (1530 vs 1370 MHz) and the resulting FP32 peak (15,667 vs 14,029 GFLOP/s). For my P100-PCIE-12GB I wrote [`device_configs/Tesla_P100-PCIE-12GB.json`](device_configs/Tesla_P100-PCIE-12GB.json): identical to the authors' P100 16 GB file except for memory size (12 vs 16 GB), bandwidth (549 vs 732 GB/s) and L2 cache (3 vs 4 MB). For the A100-SXM4-40GB and the H100 the authors already provide a file.
- I used the authors' trained predictor (`data/predictor/MLP_WAVE`) and did not retrain it.
- Four GPUs: I ran the `accelerate launch` command of `run_label_distributed.py` directly, with the same options. The authors' `install_megatron.sh` does not mention two packages that the runs need: Apex (Megatron imports its optimizer) and torchvision. I added both, and compiled only the four Apex extensions that Megatron uses here (`apex_C`, `amp_C`, `fused_layer_norm_cuda`, `fused_weight_gradient_mlp_cuda`).
- Four GPUs: Megatron imports TransformerEngine at start, but these runs use Megatron's own layers (`--transformer-impl local`, the default). Instead of compiling TransformerEngine I used an empty placeholder whose classes stop the program if they are ever used. They never were.

## Results: my measurements vs the paper's

Latency in ms. "Back to back" runs the workloads one after another as the authors' script does; "cooled" waits until the GPU is at or below 50 °C before each workload.

### Tesla T4 (inference)

| Workload | Paper | Mine, back to back | Mine, cooled |
|---|---|---|---|
| bert_large-inf-512-8 | 694.5 | 810.3 (+16.7%) | 774.7 (+11.6%) |
| bert_large-inf-512-16 | 1485.2 | 1469.5 (−1.1%) | 1467.3 (−1.2%) |
| gpt2_large-inf-1024-4 | 2505.2 | 2700.7 (+7.8%) | 2495.3 (−0.4%) |
| gpt2_large-inf-1024-8 | 4822.5 | 5576.2 (+15.6%) | 4751.5 (−1.5%) |
| opt_13-inf-2048-2 | 3889.7 | 4742.1 (+21.9%) | 4011.3 (+3.1%) |

### NVIDIA L4 (inference)

| Workload | Paper | Mine, back to back | Mine, cooled |
|---|---|---|---|
| bert_large-inf-512-8 | 409.9 | 389.0 (−5.1%) | 392.8 (−4.2%) |
| bert_large-inf-512-16 | 855.4 | 833.4 (−2.6%) | 818.8 (−4.3%) |
| gpt2_large-inf-1024-4 | 1276.3 | 1205.3 (−5.6%) | 1194.9 (−6.4%) |
| gpt2_large-inf-1024-8 | 2563.0 | 2413.2 (−5.8%) | 2407.9 (−6.1%) |
| gpt3_xl-inf-2048-2 | 3111.9 | 3155.4 (+1.4%) | 3073.6 (−1.2%) |
| opt_13-inf-2048-2 | 2229.3 | 2228.0 (−0.1%) | 2184.8 (−2.0%) |
| gpt3_27-inf-2048-2 | 3495.8 | 3426.3 (−2.0%) | 3438.7 (−1.6%) |

### NVIDIA L4 (training)

| Workload | Paper | Mine, back to back |
|---|---|---|
| bert_large-train-512-2 | 316.3 | 313.0 (−1.0%) |
| bert_large-train-512-8 | 1275.4 | 1208.9 (−5.2%) |
| gpt2_large-train-1024-1 | 967.4 | 929.3 (−3.9%) |

### A100 80 GB (training): paper's PCIe card vs my SXM card

| Workload | Paper (PCIe) | Mine (SXM), back to back |
|---|---|---|
| bert_large-train-512-2 | 213.2 | 171.3 (−19.6%) |
| bert_large-train-512-8 | 716.2 | 591.4 (−17.4%) |
| gpt2_large-train-1024-1 | 524.0 | 420.1 (−19.8%) |
| gpt2_large-train-1024-4 | 1635.7 | 1584.8 (−3.1%) |
| gpt3_xl-train-2048-1 | 2502.2 | 2398.8 (−4.1%) |
| opt_13-train-2048-1 | 1369.5 | 1337.8 (−2.3%) |
| opt_13-train-2048-2 | 3188.8 | 3094.1 (−3.0%) |
| gpt3_27-train-2048-1 | 3012.9 | 2963.1 (−1.7%) |
| switchxl4-train-512-1 | 790.1 | 713.5 (−9.7%) |
| switchxl4-train-512-2 | 1395.1 | 1205.6 (−13.6%) |

No cooled set: every workload already started at 30–42 °C. Rerunning the three smallest workloads gave the same times within 0.2%.

### A100 40 GB (inference): paper's PCIe card vs my SXM card

| Workload | Paper (PCIe) | Mine (SXM), back to back | Mine (SXM), cooled |
|---|---|---|---|
| bert_large-inf-512-8 | 205.5 | 187.9 (−8.6%) | 188.1 (−8.5%) |
| bert_large-inf-512-16 | 396.5 | 358.5 (−9.6%) | 359.0 (−9.5%) |
| gpt2_large-inf-1024-4 | 535.8 | 508.7 (−5.1%) | 509.2 (−5.0%) |
| gpt2_large-inf-1024-8 | 1084.7 | 1014.1 (−6.5%) | 1014.6 (−6.5%) |
| gpt3_xl-inf-2048-2 | 1749.5 | 1567.1 (−10.4%) | 1567.4 (−10.4%) |
| gpt3_xl-inf-2048-8 | 7479.8 | 6570.9 (−12.2%) | 6509.6 (−13.0%) |
| opt_13-inf-2048-2 | 987.9 | 898.5 (−9.0%) | 898.1 (−9.1%) |
| opt_13-inf-2048-8 | 3722.6 | 3417.4 (−8.2%) | 3416.6 (−8.2%) |
| gpt3_27-inf-2048-2 | 1741.6 | 1603.2 (−7.9%) | 1603.4 (−7.9%) |
| gpt3_27-inf-2048-8 | 7267.0 | 6644.0 (−8.6%) | 6638.7 (−8.6%) |
| switchxl4-inf-512-1 | 223.2 | 231.0 (+3.5%) | 226.3 (+1.4%) |
| switchxl4-inf-512-2 | 403.4 | 391.5 (−3.0%) | 389.0 (−3.6%) |

### H100 80 GB HBM3 (inference and training): same card as the paper

| Workload | Paper | Mine, back to back |
|---|---|---|
| bert_large-inf-512-8 | 69.8 | 70.0 (+0.2%) |
| bert_large-inf-512-16 | 136.8 | 136.8 (−0.0%) |
| gpt2_large-inf-1024-4 | 215.0 | 212.9 (−1.0%) |
| gpt2_large-inf-1024-8 | 414.3 | 411.9 (−0.6%) |
| gpt3_xl-inf-2048-2 | 620.0 | 609.3 (−1.7%) |
| gpt3_xl-inf-2048-8 | 2413.5 | 2368.6 (−1.9%) |
| opt_13-inf-2048-2 | 340.5 | 340.0 (−0.1%) |
| opt_13-inf-2048-8 | 1349.4 | 1320.3 (−2.2%) |
| gpt3_27-inf-2048-2 | 666.5 | 658.8 (−1.2%) |
| gpt3_27-inf-2048-8 | 2565.9 | 2507.7 (−2.3%) |
| switchxl4-inf-512-1 | 96.6 | 96.6 (−0.1%) |
| switchxl4-inf-512-2 | 159.4 | 159.5 (+0.1%) |
| bert_large-train-512-2 | 74.8 | 77.2 (+3.3%) |
| bert_large-train-512-8 | 236.0 | 233.8 (−0.9%) |
| gpt2_large-train-1024-1 | 184.0 | 184.2 (+0.1%) |
| gpt2_large-train-1024-4 | 638.8 | 635.2 (−0.6%) |
| gpt3_xl-train-2048-1 | 933.4 | 931.1 (−0.2%) |
| opt_13-train-2048-1 | 513.3 | 516.8 (+0.7%) |
| opt_13-train-2048-2 | 1015.9 | 1020.1 (+0.4%) |
| gpt3_27-train-2048-1 | 998.7 | 996.2 (−0.3%) |
| switchxl4-train-512-1 | 332.3 | 338.8 (+1.9%) |
| switchxl4-train-512-2 | 511.2 | 515.5 (+0.8%) |

Mean absolute difference: 0.9%. No cooled set: the GPU never exceeded 52 °C and ran at 1970 MHz on average (maximum 1980 MHz).

### Tesla V100 32 GB (inference and training): paper's PCIe card vs my SXM2 card

| Workload | Paper (PCIe) | Mine (SXM2, 250 W), back to back |
|---|---|---|
| bert_large-inf-512-8 | 257.4 | 259.0 (+0.6%) |
| bert_large-inf-512-16 | 518.3 | 518.1 (−0.0%) |
| gpt2_large-inf-1024-4 | 728.8 | 730.9 (+0.3%) |
| gpt2_large-inf-1024-8 | 1467.6 | 1471.9 (+0.3%) |
| gpt3_xl-inf-2048-2 | 2242.0 | 2222.4 (−0.9%) |
| opt_13-inf-2048-2 | 1273.7 | 1282.7 (+0.7%) |
| opt_13-inf-2048-8 | 5103.8 | 5089.4 (−0.3%) |
| gpt3_27-inf-2048-2 | 2292.8 | 2287.6 (−0.2%) |
| switchxl4-inf-512-1 | 323.1 | 313.6 (−2.9%) |
| switchxl4-inf-512-2 | 596.3 | 570.4 (−4.3%) |
| bert_large-train-512-2 | 234.3 | 243.5 (+3.9%) |
| bert_large-train-512-8 | 841.1 | 839.5 (−0.2%) |
| gpt2_large-train-1024-1 | 576.9 | 567.7 (−1.6%) |

Mean absolute difference: 1.3%. Under load the card averaged about 1400 MHz (maximum 1530 MHz) and never exceeded 58 °C.

### Tesla P100 (inference): paper's 16 GB card, my 16 GB card and my 12 GB card

| Workload | Paper (16 GB, 250 W) | Mine (16 GB, 175 W) | Mine (12 GB, 160 W) | My 12 GB vs my 16 GB |
|---|---|---|---|---|
| bert_large-inf-512-8 | 450.1 | 481.8 (+7.1%) | 549.2 (+22.0%) | +14.0% |
| bert_large-inf-512-16 | 904.7 | 989.7 (+9.4%) | 1145.0 (+26.6%) | +15.7% |
| gpt2_large-inf-1024-4 | 1303.0 | 1411.0 (+8.3%) | 1519.0 (+16.6%) | +7.6% |
| gpt2_large-inf-1024-8 | 2603.2 | 2805.4 (+7.8%) | 3017.0 (+15.9%) | +7.5% |
| opt_13-inf-2048-2 | 2283.2 | 2491.0 (+9.1%) | 3176.4 (+39.1%) | +27.5% |

**16 GB:** the same card as the paper's, but limited to 175 W instead of 250 W. It averaged 1215 MHz (maximum 1328 MHz), never exceeded 69 °C, and was 8.3% slower than the paper on average. The lower power limit is the likely reason; I could not change the limit to test it.

**12 GB:** a different version of the P100, with 25% less memory bandwidth, 3 instead of 4 MB of L2 cache and a 160 W limit. It averaged about 1200 MHz and never exceeded 51 °C. Its numbers are not a reproduction of the paper's; they test NeuSight on a GPU it has not seen. The two cards ran at almost the same clock, so comparing them shows mostly the effect of the memory.

**Second 12 GB run:** to check the result, I measured the same 5 workloads again on two 12 GB cards (same 160 W limit). Both are within 0.3% of my first run on average (at most 0.6%), and NeuSight's mean error is 47.3% on both.

| Workload | First run | Second run, card 1 | Second run, card 2 |
|---|---|---|---|
| bert_large-inf-512-8 | 549.2 | 547.9 (−0.2%) | 550.6 (+0.3%) |
| bert_large-inf-512-16 | 1145.0 | 1144.8 (−0.0%) | 1142.6 (−0.2%) |
| gpt2_large-inf-1024-4 | 1519.0 | 1521.0 (+0.1%) | 1522.9 (+0.3%) |
| gpt2_large-inf-1024-8 | 3017.0 | 3031.0 (+0.5%) | 3022.4 (+0.2%) |
| opt_13-inf-2048-2 | 3176.4 | 3157.6 (−0.6%) | 3160.2 (−0.5%) |

Files: [`results/Tesla_P100-PCIE-12GB_run2/`](results/Tesla_P100-PCIE-12GB_run2/).

### Four GPUs (training): Table 8 of the paper

GPT-2 Large and GPT-3 XL on four GPUs in one machine, with data parallel (`dp4`), tensor parallel (`tp4`) and pipeline parallel (`pp4_1`) training. These are all 11 four-GPU runs for which the paper has a measured time. The other seven runs of its Table 8 ran out of memory.

| Machine | Workload | Paper (ms) | Mine (ms) | NeuSight (ms) | NeuSight vs paper | NeuSight vs mine |
|---|---|---|---|---|---|---|
| 4× A100 | gpt2_large-train-1024-4-dp4 | 452.3 | 450.6 (−0.4%) | 510.5 | +12.9% | +13.3% |
| 4× A100 | gpt2_large-train-1024-4-tp4 | 484.9 | 483.6 (−0.3%) | 525.6 | +8.4% | +8.7% |
| 4× A100 | gpt2_large-train-1024-4-pp4_1 | 1597.6 | 1592.1 (−0.3%) | 1761.6 | +10.3% | +10.6% |
| 4× H100 | gpt2_large-train-1024-4-dp4 | 194.9 | 204.0 (+4.7%) | 214.1 | +9.9% | +5.0% |
| 4× H100 | gpt2_large-train-1024-4-tp4 | 211.1 | 222.0 (+5.1%) | 228.1 | +8.0% | +2.7% |
| 4× H100 | gpt2_large-train-1024-4-pp4_1 | 637.5 | 670.4 (+5.2%) | 650.2 | +2.0% | −3.0% |
| 4× H100 | gpt2_large-train-1024-16-dp4 | 642.1 | 672.5 (+4.7%) | 649.6 | +1.2% | −3.4% |
| 4× H100 | gpt2_large-train-1024-16-tp4 | 729.7 | 752.3 (+3.1%) | 825.1 | +13.1% | +9.7% |
| 4× H100 | gpt2_large-train-1024-16-pp4_1 | 2384.0 | 2503.1 (+5.0%) | 2638.4 | +10.7% | +5.4% |
| 4× H100 | gpt3_xl-train-2048-4-tp4 | 1010.5 | 1073.0 (+6.2%) | 1047.6 | +3.7% | −2.4% |
| 4× H100 | gpt3_xl-train-2048-4-pp4_1 | 3554.4 | 3792.3 (+6.7%) | 3717.0 | +4.6% | −2.0% |

- **4× A100:** within 0.4% of the paper. The clocks were about 1,400 MHz (maximum 1,410 MHz).
- **4× H100:** 3–7% slower than the paper, 5.1% on average. The clock was locked: under full load all four GPUs ran at exactly 1,830 MHz (maximum 1,980 MHz) at about 570 W of 700 W and at most 54 °C, and `nvidia-smi` reported no reason for slowing down. My single H100 averaged 1,970 MHz. Repeating one run gave 672.3 ms instead of 672.5 ms.

Files: [`results/NVIDIA_A100-SXM4-40GB_x4/`](results/NVIDIA_A100-SXM4-40GB_x4/), [`results/NVIDIA_H100_80GB_HBM3_x4/`](results/NVIDIA_H100_80GB_HBM3_x4/). In the H100 folder, use `clock_check/clock.csv` for the clock: `gpu_during_run.csv` was overwritten when I restarted the cell, and shows the GPUs without load. The restart also replaced the logs of the first four H100 runs with a "port in use" error. Their times in the `.json` files are from the first start, and the repeated run in `clock_check/` confirms one of them.

## Results: NeuSight's predictions vs measurements

Error = (prediction − measurement) / measurement. Positive means NeuSight predicted too slow.

### Mean absolute error per GPU

| GPU | vs paper's measurements | vs mine, back to back | vs mine, cooled |
|---|---|---|---|
| Tesla T4 | 18.5% | 13.5% | 15.8% |
| NVIDIA L4 (7 inference + 3 training) | 12.4% | 10.1% | 11.3% (inference only) |
| A100 80 GB (training) | 7.6% (PCIe) | 16.2% (SXM) | – |
| A100 40 GB (inference) | 6.5% (PCIe) | 12.5% (SXM) | 12.8% (SXM) |
| H100 (12 inference + 10 training) | 6.3% | 6.5% | – |
| V100 (10 inference + 3 training) | 6.6% (PCIe) | 4.9% (SXM2) | – |
| P100 16 GB (5 inference) | 7.1% | 5.8% | – |
| P100 12 GB (same 5) | – | 47.3% | – |
| 4× A100 40 GB (3 training) | 10.5% | 10.9% | – |
| 4× H100 (8 training) | 6.6% | 4.2% | – |
| All 11 four-GPU runs | 7.7% | 6.0% | – |

For the A100s and V100, the "paper" column uses NeuSight's prediction for the paper's card and the "mine" columns its prediction for my card (SXM or SXM2).

### Per workload

**Tesla T4**

| Workload | NeuSight | vs paper | vs mine | vs mine, cooled |
|---|---|---|---|---|
| bert_large-inf-512-8 | 939.9 | +35.3% | +16.0% | +21.3% |
| bert_large-inf-512-16 | 1968.1 | +32.5% | +33.9% | +34.1% |
| gpt2_large-inf-1024-4 | 2616.6 | +4.4% | −3.1% | +4.9% |
| gpt2_large-inf-1024-8 | 5214.6 | +8.1% | −6.5% | +9.7% |
| opt_13-inf-2048-2 | 4361.6 | +12.1% | −8.0% | +8.7% |

**NVIDIA L4**

| Workload | NeuSight | vs paper | vs mine | vs mine, cooled |
|---|---|---|---|---|
| bert_large-inf-512-8 | 350.1 | −14.6% | −10.0% | −10.9% |
| bert_large-inf-512-16 | 681.1 | −20.4% | −18.3% | −16.8% |
| gpt2_large-inf-1024-4 | 1135.9 | −11.0% | −5.8% | −4.9% |
| gpt2_large-inf-1024-8 | 2299.0 | −10.3% | −4.7% | −4.5% |
| opt_13-inf-2048-2 | 1599.8 | −28.2% | −28.2% | −26.8% |
| gpt3_xl-inf-2048-2 | 2790.3 | −10.3% | −11.6% | −9.2% |
| gpt3_27-inf-2048-2 | 3225.7 | −7.7% | −5.9% | −6.2% |
| bert_large-train-512-2 | 326.8 | +3.3% | +4.4% | – |
| bert_large-train-512-8 | 1076.5 | −15.6% | −10.9% | – |
| gpt2_large-train-1024-1 | 940.2 | −2.8% | +1.2% | – |

**A100 80 GB (training)**

| Workload | NeuSight, PCIe | vs paper | NeuSight, SXM | vs mine |
|---|---|---|---|---|
| bert_large-train-512-2 | 213.4 | +0.1% | 211.1 | +23.2% |
| bert_large-train-512-8 | 719.1 | +0.4% | 709.5 | +20.0% |
| gpt2_large-train-1024-1 | 496.6 | −5.2% | 490.7 | +16.8% |
| gpt2_large-train-1024-4 | 1797.5 | +9.9% | 1778.1 | +12.2% |
| gpt3_xl-train-2048-1 | 3200.3 | +27.9% | 3121.7 | +30.1% |
| opt_13-train-2048-1 | 1499.2 | +9.5% | 1490.0 | +11.4% |
| opt_13-train-2048-2 | 3062.6 | −4.0% | 2982.2 | −3.6% |
| gpt3_27-train-2048-1 | 2946.7 | −2.2% | 2890.1 | −2.5% |
| switchxl4-train-512-1 | 879.7 | +11.4% | 866.8 | +21.5% |
| switchxl4-train-512-2 | 1469.9 | +5.4% | 1454.4 | +20.6% |

**A100 40 GB (inference).** NeuSight's predictions for the PCIe and SXM cards are identical, because the two description files differ only in the name.

| Workload | NeuSight | vs paper (PCIe) | vs mine (SXM) | vs mine, cooled |
|---|---|---|---|---|
| bert_large-inf-512-8 | 216.7 | +5.4% | +15.3% | +15.2% |
| bert_large-inf-512-16 | 414.1 | +4.5% | +15.5% | +15.4% |
| gpt2_large-inf-1024-4 | 576.2 | +7.5% | +13.3% | +13.1% |
| gpt2_large-inf-1024-8 | 1179.4 | +8.7% | +16.3% | +16.3% |
| gpt3_xl-inf-2048-2 | 1821.6 | +4.1% | +16.2% | +16.2% |
| gpt3_xl-inf-2048-8 | 7012.6 | −6.2% | +6.7% | +7.7% |
| opt_13-inf-2048-2 | 943.9 | −4.5% | +5.1% | +5.1% |
| opt_13-inf-2048-8 | 3736.6 | +0.4% | +9.3% | +9.4% |
| gpt3_27-inf-2048-2 | 1849.9 | +6.2% | +15.4% | +15.4% |
| gpt3_27-inf-2048-8 | 7168.1 | −1.4% | +7.9% | +8.0% |
| switchxl4-inf-512-1 | 262.6 | +17.6% | +13.7% | +16.0% |
| switchxl4-inf-512-2 | 449.8 | +11.5% | +14.9% | +15.6% |

**H100 80 GB HBM3**

| Workload | NeuSight | vs paper | vs mine |
|---|---|---|---|
| bert_large-inf-512-8 | 86.2 | +23.4% | +23.1% |
| bert_large-inf-512-16 | 154.8 | +13.2% | +13.2% |
| gpt2_large-inf-1024-4 | 208.4 | −3.1% | −2.1% |
| gpt2_large-inf-1024-8 | 442.5 | +6.8% | +7.4% |
| gpt3_xl-inf-2048-2 | 658.3 | +6.2% | +8.1% |
| gpt3_xl-inf-2048-8 | 2506.7 | +3.9% | +5.8% |
| opt_13-inf-2048-2 | 333.5 | −2.0% | −1.9% |
| opt_13-inf-2048-8 | 1407.9 | +4.3% | +6.6% |
| gpt3_27-inf-2048-2 | 671.0 | +0.7% | +1.9% |
| gpt3_27-inf-2048-8 | 2577.0 | +0.4% | +2.8% |
| switchxl4-inf-512-1 | 90.5 | −6.3% | −6.2% |
| switchxl4-inf-512-2 | 163.3 | +2.5% | +2.4% |
| bert_large-train-512-2 | 85.2 | +14.0% | +10.3% |
| bert_large-train-512-8 | 277.6 | +17.6% | +18.7% |
| gpt2_large-train-1024-1 | 214.1 | +16.4% | +16.2% |
| gpt2_large-train-1024-4 | 649.6 | +1.7% | +2.3% |
| gpt3_xl-train-2048-1 | 944.8 | +1.2% | +1.5% |
| opt_13-train-2048-1 | 520.8 | +1.5% | +0.8% |
| opt_13-train-2048-2 | 1014.5 | −0.1% | −0.5% |
| gpt3_27-train-2048-1 | 1014.6 | +1.6% | +1.8% |
| switchxl4-train-512-1 | 341.0 | +2.6% | +0.7% |
| switchxl4-train-512-2 | 557.8 | +9.1% | +8.2% |

**Tesla V100 32 GB**

| Workload | NeuSight, PCIe | vs paper | NeuSight, SXM2 | vs mine |
|---|---|---|---|---|
| bert_large-inf-512-8 | 271.4 | +5.4% | 249.4 | −3.7% |
| bert_large-inf-512-16 | 533.5 | +2.9% | 498.9 | −3.7% |
| gpt2_large-inf-1024-4 | 756.3 | +3.8% | 711.6 | −2.6% |
| gpt2_large-inf-1024-8 | 1526.0 | +4.0% | 1433.2 | −2.6% |
| gpt3_xl-inf-2048-2 | 2403.6 | +7.2% | 2228.7 | +0.3% |
| opt_13-inf-2048-2 | 1189.0 | −6.7% | 1099.6 | −14.3% |
| opt_13-inf-2048-8 | 4859.9 | −4.8% | 4566.5 | −10.3% |
| gpt3_27-inf-2048-2 | 2445.7 | +6.7% | 2266.5 | −0.9% |
| switchxl4-inf-512-1 | 375.0 | +16.1% | 343.5 | +9.5% |
| switchxl4-inf-512-2 | 603.6 | +1.2% | 550.7 | −3.5% |
| bert_large-train-512-2 | 266.1 | +13.6% | 247.5 | +1.7% |
| bert_large-train-512-8 | 867.1 | +3.1% | 793.6 | −5.5% |
| gpt2_large-train-1024-1 | 634.8 | +10.0% | 594.8 | +4.8% |

**Tesla P100**

| Workload | NeuSight, 16 GB | vs paper | vs mine (16 GB) | NeuSight, 12 GB | vs mine (12 GB) |
|---|---|---|---|---|---|
| bert_large-inf-512-8 | 537.8 | +19.5% | +11.6% | 721.5 | +31.4% |
| bert_large-inf-512-16 | 943.0 | +4.2% | −4.7% | 1729.8 | +51.1% |
| gpt2_large-inf-1024-4 | 1364.3 | +4.7% | −3.3% | 2427.5 | +59.8% |
| gpt2_large-inf-1024-8 | 2782.5 | +6.9% | −0.8% | 4965.9 | +64.6% |
| opt_13-inf-2048-2 | 2283.9 | +0.0% | −8.3% | 4113.1 | +29.5% |

All numbers are in [`predictions/comparison.csv`](predictions/comparison.csv).

## Sensitivity test: P100 description file

To find out why NeuSight's prediction for the 12 GB P100 is so far off, I started from the authors' 16 GB P100 description file and changed one value at a time to the 12 GB card's value. Change in NeuSight's prediction compared with the unchanged 16 GB file:

| Changed value | bert_large-inf-512-16 | gpt2_large-inf-1024-8 | opt_13-inf-2048-2 |
|---|---|---|---|
| Memory bandwidth only (732 → 549 GB/s, −25%) | +80.0% | +77.1% | +78.1% |
| L2 cache only (4 → 3 MB) | −17.6% | −17.8% | −18.1% |
| Memory size only (16 → 12 GB) | +3.3% | +1.1% | +1.4% |
| All three (= the 12 GB card) | +83.4% | +78.5% | +80.1% |

Files: [`predictions_ablation/`](predictions_ablation/).

## Extra checks

[`extra_checks.py`](extra_checks.py) calls the authors' trained predictor to look inside single predictions. It runs on the CPU in about a minute and doesn't change anything in `NeuSight/`. The worked example, the wave curve and the P100 sweep in my slides come from it.

```bash
/content/venv/bin/python extra_checks.py --neusight NeuSight --out results/extra_checks
```

| Output file | What it shows |
|---|---|
| `1_worked_example.json` | One fully connected layer of BERT-Large (batch 16) on the H100: 1,024 tiles, 8 waves, utilization 0.767, 0.345 ms predicted vs 0.370 ms measured by the authors |
| `1b_bert_layer.csv` | Every kernel of one BERT-Large layer on the H100, predicted and measured (by the authors). The two largest fully connected layers are predicted 35% and 16% too slow; this is where BERT's error on the H100 comes from |
| `2_figure5_neusight.csv` | NeuSight's prediction for the kernels of the paper's Figure 5 (256×256 matrix multiplication on the V100) |
| `3_p100_test.csv` | The P100 test above, with the utilization and the limit of the fully connected layers |
| `4a_bandwidth_minus25.csv` | 25% less bandwidth on every GPU |
| `4b_p100_sweep.csv` | P100 bandwidth from 366 to 1200 GB/s |

## Check: my predictions vs the authors' published predictions

I reran NeuSight from scratch (new output folder, so every operator graph was rebuilt rather than reused from the authors' files) for all 77 workloads for which the authors published a prediction on the GPUs used here (T4, L4, A100 80 GB PCIe, A100 40 GB PCIe, H100, V100 PCIe, P100 16 GB).

- 76 of 77 match the authors' predictions to within 0.01 ms.
- 1 differs by 0.015 ms out of 1470 ms (0.001%): Switch Transformer training, batch 2, A100 80 GB PCIe. Switch Transformer is the only model NeuSight traces in full (all layers) instead of tracing one layer and multiplying, so floating-point rounding has the most room to accumulate there.

Full list: [`predictions/check_vs_authors.csv`](predictions/check_vs_authors.csv).

The 11 four-GPU predictions are also equal to the authors' (rounded to 0.1 ms): see the columns `neusight_authors_ms` / `ns_authors` and `neusight_mine_ms` / `ns_mine` in the two `comparison_4gpu.csv` files.

## Observations

**1. On the T4, temperature decides the result.** Back to back, 4 of 5 workloads were 8–22% slower than the paper. The same OPT workload measured 3797.5 ms when the GPU started at 40 °C, 4340.3 ms at 58 °C and 4742.1 ms in the hot back-to-back run, a 25% spread. Under load the T4 averaged about 780 MHz of its 1590 MHz maximum, drawing about 61 W of its 70 W limit: it is power- and heat-limited. Cooled, 4 of 5 workloads match the paper within about 3%. The remaining gap (BERT batch 8, +11.6%) is the shortest workload, where fixed per-run overheads weigh most; I have not confirmed this.

**2. On the other GPUs, temperature doesn't matter.** On the L4 and A100 40 GB, cooled and back-to-back runs agree within 1–2% (A100 40 GB: within 1%, except Switch Transformer within 2%). The L4 ran at about 1380 MHz of 2040 MHz and 62 W of 72 W; the A100s stayed between 1095 and 1410 MHz (1410 MHz is their maximum). The H100, V100, P100 12 GB and P100 16 GB never exceeded 52, 58, 51 and 69 °C.

**3. My A100s are faster than the paper's because they have a higher power limit.** Colab gave me SXM A100s both times (400 W); the paper used PCIe A100s (250–300 W). Mine were 5–13% faster on 40 GB inference and 2–20% faster on 80 GB training. Three other GPUs support this explanation:

- **H100, same card as the paper:** my measurements are within 0.9% of the paper's on average, so my setup and method reproduce the authors' measurements when the hardware is the same.
- **V100, different card but same power limit:** my SXM2 card was limited to 250 W, like the paper's PCIe card, and measured within 1.3% of it on average, although an SXM2 V100 is specified for a higher clock.
- **P100 16 GB, same card but lower power limit:** my card was limited to 175 W instead of 250 W, averaged 1215 of 1328 MHz, and was 8.3% slower than the paper's.

So the difference follows the power limit, not the card's form factor. NVIDIA's [A100 80 GB data sheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-a4-nvidia-1485612-r12-web.pdf) points the same way: it gives the 250 W PCIe card 90% of the performance of the 400 W SXM card. I did not test the power limit directly.

One part is still open. On A100 80 GB training, the small workloads (BERT, GPT-2 batch 1) differ most, 17–20%, against 2–4% for most of the large ones, and the power limit alone explains only about 10%. A fixed overhead per run doesn't explain it either: then the gap in ms would be the same for small and large batches, but for BERT it grows from 42 ms (batch 2) to 125 ms (batch 8).

**4. NeuSight's largest errors come from NeuSight, not from the measurements.** The worst workloads are just as wrong against my measurements as against the paper's: L4 OPT −28.2% vs −28.2%, T4 BERT batch 16 +32.5% vs +33.9%, A100 80 GB GPT3-XL training +27.9% vs +30.1%, H100 BERT batch 8 +23.4% vs +23.1%.

**5. NeuSight predicts L4 inference too fast.** All 7 L4 inference errors are negative, against both the paper's and my measurements: a systematic bias on this GPU. In training, 2 of 3 are negative against the paper's measurements.

**6. On the H100, NeuSight overestimates the short workloads.** It is within about 3% on most large workloads, but 13–23% too slow on BERT inference and on the three smallest training workloads, again against both sets of measurements. The paper explains the higher error on small models with "library overheads". But NeuSight ignores overheads, which would make its prediction too fast, not too slow. For BERT inference, the per-kernel numbers show another cause: the predicted utilization of the largest fully connected layers is too low ([`1b_bert_layer.csv`](#extra-checks)).

**7. NeuSight can't see power limits.** A GPU is described to NeuSight by memory size, bandwidth, SM count, cores per SM, clock, FP32 peak and L2 size. The PCIe and SXM A100 40 GB have identical values, so NeuSight predicts identical times for both, yet they measured 5–13% apart. Against my SXM cards, NeuSight overestimates on almost every workload, and its mean error doubles (6.5% → 12.5% on 40 GB, 7.6% → 16.2% on 80 GB).

**8. On the T4, the sign of the error depends on temperature.** Against my hot back-to-back runs, NeuSight was 3–8% too fast on GPT-2 and OPT; against my cooled runs it was 5–10% too slow. A single error number hides this.

**9. The clock in the description file is not the clock the card runs at.** My V100-SXM2 is specified for 1530 MHz (the PCIe V100: 1370 MHz), so NeuSight predicts it 6–9% faster than the paper's card. Under its 250 W limit it averaged about 1400 MHz and measured the same as the paper's card. Its mean error against my measurements (4.9%) is lower than against the paper's (6.6%) only because NeuSight predicts the PCIe V100 too slow on 10 of 13 workloads and the higher clock happens to offset that. Together with the A100 (identical description, different speed), this shows that the sustained clock, set by the power limit, is what NeuSight would need to know.

**10. NeuSight is not most accurate on the GPUs it was trained on.** The T4 is one of its five training GPUs, yet it has the highest error (18.5% against the paper's measurements). The V100, P100 and A100 40 GB, also training GPUs, are at 6.5–7.1%, and the unseen H100 and A100 80 GB at 6.3% and 7.6%. The unseen L4 is at 12.4%. Being in the training set does not by itself make a GPU easy to predict.

**11. On a P100 version it was not trained on, NeuSight's network breaks.** With 25% less bandwidth, a kernel that is entirely memory-bound can become at most 33% slower (1/0.75). From the bandwidth change alone, NeuSight predicts the P100 77–80% slower for all three models, while my real 12 GB card was only 8–28% slower than my real 16 GB card (and part of that comes from its smaller L2 cache and slightly lower power limit). Less L2 cache makes NeuSight predict a *faster* GPU (−18%), the opposite of what a smaller cache should do. Memory size barely matters (1–3%), as expected. The [extra checks](#extra-checks) show where this comes from:

- **It is the neural network.** The tiles, the waves and the roofline limit of the large fully connected layers stay the same (they are limited by compute, not by memory). Only the utilization that the network predicts for fully connected layers changes, from 0.67–0.70 to 0.34–0.36. These layers are 79–94% of the predicted time.
- **The prediction is only right near the training value.** In a sweep of the P100's bandwidth (GPT-2 Large, batch 8), it fits around 732 GB/s, the value in the training data. It rises to 3.0× at 400 GB/s, where physics allows at most 1.8×, and also to 1.35× at 900 GB/s, although more bandwidth can't make a GPU slower.
- **The size of the jump is special to the P100.** On the other seven GPUs, 25% less bandwidth changes the prediction by −32% to +23%. But the P4 and the T4 even get *faster* with less bandwidth on some models, which is also impossible.

All per-SM values of the 12 GB card lie inside the range of the five training GPUs, so NeuSight is not extrapolating to an extreme GPU. It is the combination that is new: five training GPUs give the networks only five points to learn from. The roofline stops predictions that are too fast, but nothing stops predictions that are too slow.

**12. With four GPUs, the clock explains the difference again.** On the A100s, which ran at their normal clock, the paper's times come back within 0.4%. On the H100s the clock was locked 8% below its maximum, and the times are 3–7% longer. The connection between the GPUs was also different (in my machine each H100 has 6 NVLink links to each of the other three; in the paper's DGX machine all 18 links of a GPU go through a switch), but it cannot be the main reason: pipeline parallel training sends almost no data, and it is 5–7% slower as well. NeuSight reads only the maximum clock from the description file, so it cannot see this. Its error against my H100 times (4.2%) is lower than against the paper's (6.6%) only because it predicts most runs too slow and my cards happened to be slower.

**13. In a new folder, the released code predicts data parallel training wrongly.** For `dp4`, each GPU gets a quarter of the batch. `predictor.py` looks for the operator graph with this smaller batch size, but if that graph does not exist yet, it traces the model with the full batch size and saves it under the name of the small one. For GPT-2 Large with batch size 4 on the A100s it then predicts 1,760.6 ms instead of 510.5 ms. The graphs in the authors' repository are right, probably because they ran the single-GPU workloads first. If the single-GPU workload with the per-GPU batch size is predicted first, all 11 predictions are equal to the authors' files. I did not change their code.

**14. The measured four-GPU step includes the weight update, NeuSight's prediction does not.** In the Megatron mode of `accelerate`, the call that `collect_label_distributed.py` measures runs the forward pass, the backward pass and the optimizer. NeuSight predicts only the forward and the backward pass and the communication. The paper's times are measured with the same script, so the comparison with the paper is not affected.

## Not reproduced

| Paper's experiment | Why not |
|---|---|
| Tesla P4 | I could not find one to rent. One appeared on Vast.ai, but it was gone before I could run it. |
| AMD MI100, MI210, MI250 | MI100 and MI210 not available on demand; MI250 mostly offered as reserved 4-GPU machines. It would also need PyTorch for ROCm (AMD's version of CUDA), and I do not know how to write or read ROCm code. |
| Kernel fusion (L4, A100 40 GB, H100) | Separate experiment with its own script (`run_label_fusion.py`); not run due to time. |
| FP16 matrix multiplication on the H100's Tensor Cores | Separate experiment with its own script (`fp16mm_exp.py`); I used the time for the main result. |
| Several machines (Table 9, up to 3,840 nodes) | The paper has only predictions here, no measurements to compare with. |
| The other methods (Habitat, Li et al., roofline) | I used the numbers from the paper and the authors' result files; I did not run these methods again. |
| Retraining NeuSight's MLPs and rebuilding its training data | I used the authors' trained predictor. Rebuilding the training data requires measuring tens of thousands of kernels on each of the five training GPUs (P4, P100, V100, T4, A100 40 GB PCIe). |

## AI-generated parts

- **My work:** I chose the paper, rented the GPUs, ran all measurements and predictions, and added extra runs (a second P100, a repeated run on two more 12 GB cards, and four GPUs). I compared the results with the paper's and tried to understand the differences.
- **Not AI-generated:** everything in `NeuSight/` is the authors' code, unmodified. All measurements and predictions are produced by the authors' scripts (`collect_label.py`, `collect_label_distributed.py`, `pred.py`).
- **AI-generated (Claude, Anthropic), run and checked by me:** the notebook cells around those scripts:
  - environment setup and GitHub push cells
  - the loops that run the authors' scripts over all workloads, including the cooled variant (waiting for ≤ 50 °C) and the `nvidia-smi` logging
  - the comparison code that produced the tables above, `comparison.csv` and `check_vs_authors.csv`
  - the values in `device_configs/NVIDIA_A100-SXM4-80GB.json`, `device_configs/Tesla_V100-SXM2-32GB.json` and `device_configs/Tesla_P100-PCIE-12GB.json`, taken from NVIDIA's specifications
  - the P100 description-file test (`predictions_ablation/`), the comparison of the two P100 cards and `extra_checks.py`
  - the Vast.ai setup for the H100, V100 and P100
  - the setup of the four-GPU runs (Megatron-LM, Apex, the placeholder for TransformerEngine) and their comparison
- **Made together by me and AI:** this README and the slides. They are based on my results and notes. I decided what goes in and what changes, and I checked them. The text and the graphics were made with AI, also the speaker notes of the slides.

## Licence

The code in [`NeuSight/`](NeuSight/) is © 2025 Georgia Institute of Technology and Microsoft Corporation, under the MIT licence ([`NeuSight/LICENSE`](NeuSight/LICENSE)).
