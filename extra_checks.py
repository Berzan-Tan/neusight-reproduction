"""Extra checks for the presentation (AI-generated, runs on the CPU in a few minutes).

It only calls the authors' trained predictor. Nothing in the NeuSight folder is changed.

  1. worked example: one fully connected layer of BERT-Large on the H100, then every kernel of one BERT layer
  2. the kernels of the paper's Figure 5 (256x256 matrix multiplication, V100)
  3. P100 test: which part of the prediction changes when one value of the description file changes
  4. memory bandwidth: -25% on every GPU, and a sweep on the P100

Usage:  python extra_checks.py --neusight <path to the NeuSight folder> --out <output folder>
"""
import argparse, ast, json, os, sys
from pathlib import Path
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--neusight", default="NeuSight")
ap.add_argument("--out", default="results/extra_checks")
a = ap.parse_args()
NS, OUT = Path(a.neusight).resolve(), Path(a.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(NS))
ROOT = NS / "scripts/asplos"
os.chdir(ROOT)

from neusight.Prediction.predictor import OperatorPredictor
from neusight.Prediction.aggregator import aggregate_latency

P = OperatorPredictor(ROOT / "data/predictor/MLP_WAVE", ROOT / "data/dataset/train")
LAYERS = {"bert_large-inf-512-16": 24, "gpt2_large-inf-1024-8": 36, "opt_13-inf-2048-2": 24}
LISTS = ["FwOps", "BwOps", "AccOps", "InputShapes", "OutputShape"]


def gpu(name, **changes):
    return {**json.load(open(ROOT / f"data/device_configs/{name}.json")), **changes}


def graph(workload):
    return pd.read_csv(ROOT / f"results/opgraph/{workload}.csv", converters={c: ast.literal_eval for c in LISTS})


def total(workload, cfg):
    """Whole-model prediction in ms (same steps as the authors' pred.py)."""
    df = graph(workload)
    df[["fw_latency", "bw_latency", "acc_latency"]] = df.apply(lambda x: P.predict(cfg, x), axis=1)
    df["bwall_latency"] = df.bw_latency + df.acc_latency
    df["e2e_latency"] = df.fw_latency + df.bwall_latency
    return aggregate_latency(df, workload.split("-")[0], distributed=False, dp_degree=1, pp_degree=1,
                             pp_num_microbatch=1, tp_degree=1, fusion=False, n_layer=LAYERS[workload])[0]


# record what the network decides for every kernel
LOG = []
def record(kind):
    m = getattr(P, kind + "_predictor")
    original = m.predict
    def f(opname, kernel_arguments, device_config):
        s = original(opname=opname, kernel_arguments=dict(kernel_arguments), device_config=device_config)
        n = m.model
        LOG.append(dict(kind=kind, op=opname[0], tile=[int(t) for t in n.last_tiles.flatten()],
                        tiles=int(n.last_num_block.item()), waves=int(n.last_num_wave.item()),
                        alpha=n.last_gamma.item(), beta=n.last_alpha.item(),   # the code swaps the paper's names
                        utilization=n.last_bw_util.item(), limit_gflops=n.last_roofline_bw.item(), ms=s * 1000))
        return s
    m.predict = f
for k in ["linear", "bmm", "vec", "softmax", "ln"]:
    record(k)

# 1 ---------------------------------------------------------------------------------------------
print("\n1. Worked example: BERT-Large, batch 16, H100, query projection")
g = "NVIDIA_H100_80GB_HBM3"
cfg, w = gpu(g), "bert_large-inf-512-16"
row = graph(w).query("Name == 'bert_encoder_layer_0_attention_self_query'").iloc[0]
LOG.clear(); P.predict(cfg, row); k = LOG[0]
label = pd.read_csv(ROOT / f"label/{g}/{w}.csv").set_index("Name").loc[row["Name"], "fw_latency"]
flop = 2 * 8192 * 1024 * 1024
tile_us = 2 * k["tile"][0] * k["tile"][1] * k["tile"][2] / (cfg["SingleFLOPs"] * 1e9 / cfg["Num_Sm"]) * 1e6
ex = dict(tile=k["tile"], tiles=k["tiles"], SMs=cfg["Num_Sm"], waves=k["waves"], alpha=k["alpha"], beta=k["beta"],
          utilization=k["utilization"], one_tile_us=tile_us, predicted_ms=k["ms"], measured_by_authors_ms=label,
          roofline_only_ms=flop / (cfg["SingleFLOPs"] * 1e9) * 1e3)
for n, v in ex.items():
    print(f"   {n:24s} {v if not isinstance(v, float) else round(v, 4)}")
json.dump(ex, open(OUT / "1_worked_example.json", "w"), indent=1)

print("\n   Every kernel of one BERT-Large layer (prediction by NeuSight, measurement by the authors)")
g = graph(w); names = list(g["Name"])
first, last = names.index("bert_encoder_layer_0_attention_self_query"), names.index("bert_encoder_layer_0_output_layer_norm")
measured = pd.read_csv(ROOT / "label/NVIDIA_H100_80GB_HBM3" / f"{w}.csv").set_index("Name")["fw_latency"]
rows = []
for _, x in g.iloc[first:last + 1].iterrows():
    LOG.clear(); ms = P.predict(cfg, x)[0]
    rows.append(dict(kernel=x["Name"].replace("bert_encoder_layer_0_", ""), kind=LOG[0]["kind"] if LOG and ms > 0 else "none",
                     predicted_ms=ms, measured_ms=measured[x["Name"]]))
df = pd.DataFrame(rows); df.to_csv(OUT / "1b_bert_layer.csv", index=False)
print(df[df.kind != "none"].round(3).to_string(index=False))
print(f"   one layer: {df.predicted_ms.sum():.2f} ms predicted, {df.measured_ms.sum():.2f} ms measured")

# 2 ---------------------------------------------------------------------------------------------
print("\n2. Figure 5: batches of (256x256)x(256x256) on the V100")
rows = []
for B in [1, 5] + list(range(10, 301, 10)):
    LOG.clear()
    s = P.bmm_predictor.predict(["bmm"], {"B": B, "M": 256, "N": 256, "K": 256}, gpu("Tesla_V100-PCIE-32GB"))
    rows.append(dict(batch=B, waves=LOG[0]["waves"], utilization=LOG[0]["utilization"], ms=s * 1000,
                     tflops=2 * B * 256**3 / s / 1e12))
df = pd.DataFrame(rows); df.to_csv(OUT / "2_figure5_neusight.csv", index=False)
print(df.iloc[::5].round(3).to_string(index=False))

# 3 ---------------------------------------------------------------------------------------------
print("\n3. P100: change against the 16 GB description file")
base = gpu("Tesla_P100-PCIE-16GB")
tests = {"16GB": {}, "bandwidth": dict(Mem_Bw=549), "L2": dict(L2Cache=3), "memory": dict(Dev_Mem=12),
         "12GB": dict(Mem_Bw=549, L2Cache=3, Dev_Mem=12)}
rows = []
for w in LAYERS:
    for t, ch in tests.items():
        cfg = {**base, **ch}
        LOG.clear(); [P.predict(cfg, x) for _, x in graph(w).iterrows()]
        d = pd.DataFrame(LOG); fc = d[d.kind == "linear"]
        rows.append(dict(workload=w, changed=t, total_ms=total(w, cfg), fc_share=fc.ms.sum() / d.ms.sum(),
                         fc_limit_gflops=fc.limit_gflops.min(),
                         fc_utilization=(fc.utilization * fc.ms).sum() / fc.ms.sum()))
df = pd.DataFrame(rows)
df["change_%"] = 100 * (df.total_ms / df.groupby("workload").total_ms.transform("first") - 1)
df.to_csv(OUT / "3_p100_test.csv", index=False); print(df.round(3).to_string(index=False))

# 4 ---------------------------------------------------------------------------------------------
print("\n4a. 25% less memory bandwidth, change of the prediction in %")
rows = []
for n in ["Tesla_P4", "Tesla_P100-PCIE-16GB", "Tesla_T4", "Tesla_V100-PCIE-32GB", "NVIDIA_A100-PCIE-40GB",
          "NVIDIA_A100_80GB_PCIe", "NVIDIA_L4", "NVIDIA_H100_80GB_HBM3"]:
    c = gpu(n)
    rows.append({"GPU": n, **{w: 100 * (total(w, {**c, "Mem_Bw": 0.75 * c["Mem_Bw"]}) / total(w, c) - 1) for w in LAYERS}})
df = pd.DataFrame(rows); df.to_csv(OUT / "4a_bandwidth_minus25.csv", index=False); print(df.round(1).to_string(index=False))

print("\n4b. P100 bandwidth sweep, GPT-2 Large, batch 8")
w = "gpt2_large-inf-1024-8"
t0 = total(w, base)
df = pd.DataFrame([dict(bandwidth=b, ms=total(w, {**base, "Mem_Bw": b})) for b in
                   [366, 400, 433, 466, 500, 525, 549, 575, 600, 625, 650, 675, 700, 732, 766, 800, 850, 900, 950, 1000, 1100, 1200]])
df["relative"] = df.ms / t0
df.to_csv(OUT / "4b_p100_sweep.csv", index=False); print(df.round(3).to_string(index=False))
print("\nSaved in", OUT)
