"""Where the deployed two-tier detector errs, per attack class.

Scores the whole CICIDS2017 test split (data/test_data.parquet, 447,275 flows)
with the deployed artifacts, offline:
  * gate: jetson/model/anomaly_{scaler,autoencoder}.pkl on the 77 leak-free
    features, forward when reconstruction MSE >= threshold (q = 0.995), and at
    the other quantiles of Table 4.15 (thresholds from the gate's operating
    points, results/ml_08_anomaly_gate/gate_operating_points.csv if present,
    else the values printed in the thesis);
  * classifier: jetson/model/ids_rf.onnx (the deployed 200-tree forest; its
    predictions match the PySpark PipelineModel 100% on replayed flows) on the
    SHAP Top-30.
Writes results/ml_12_error_analysis/{per_class.csv,by_quantile.csv}.
"""
import json
import os

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "jetson", "model")
OUT = os.path.join(ROOT, "results", "ml_12_error_analysis")

gate_cols = json.load(open(os.path.join(M, "anomaly_feature_columns.json")))
clf_cols = json.load(open(os.path.join(M, "feature_columns.json")))
thr = json.load(open(os.path.join(M, "anomaly_threshold.json")))["threshold"]

df = pd.read_parquet(os.path.join(ROOT, "data", "test_data.parquet"),
                     columns=sorted(set(gate_cols) | set(clf_cols)) + ["label", "label_binary"])
df["label"] = df["label"].str.replace("\ufffd", "-", regex=False)


def matrix(cols, dtype):
    x = df[cols].to_numpy(dtype=np.float64)
    x[~np.isfinite(x)] = 0.0           # same NaN/Inf policy as the edge
    return x.astype(dtype)


scaler = joblib.load(os.path.join(M, "anomaly_scaler.pkl"))
ae = joblib.load(os.path.join(M, "anomaly_autoencoder.pkl"))
xs = scaler.transform(matrix(gate_cols, np.float64))
mse = np.mean((xs - ae.predict(xs)) ** 2, axis=1)

sess = ort.InferenceSession(os.path.join(M, "ids_rf.onnx"), providers=["CPUExecutionProvider"])
xc = matrix(clf_cols, np.float32)
pred = np.concatenate([np.asarray(sess.run([sess.get_outputs()[0].name],
                                           {sess.get_inputs()[0].name: xc[i:i + 50000]})[0]).reshape(-1)
                       for i in range(0, len(xc), 50000)]).astype(int)
y = df["label_binary"].to_numpy().astype(int)

fwd = mse >= thr
rows = []
for cls, g in df.groupby("label"):
    idx = g.index.to_numpy()
    attack = cls != "BENIGN"
    rows.append({
        "class": cls, "n": len(idx),
        "gate_forward_pct": 100 * fwd[idx].mean(),
        "classifier_attack_pct": 100 * (pred[idx] == 1).mean(),
        "end_to_end_attack_pct": 100 * (fwd[idx] & (pred[idx] == 1)).mean(),
        "missed_by_gate": int((attack * ~fwd[idx]).sum()),
        "missed_by_classifier": int((attack * (fwd[idx] & (pred[idx] == 0))).sum()),
    })
pc = pd.DataFrame(rows).sort_values("n", ascending=False)
pc.to_csv(os.path.join(OUT, "per_class.csv"), index=False, float_format="%.2f")

# End-to-end recall/precision as the gate threshold moves (Table 4.15 points)
ops = os.path.join(ROOT, "results", "ml_08_anomaly_gate", "gate_operating_points.csv")
if os.path.exists(ops):
    o = pd.read_csv(ops)
    qs = list(zip(o.iloc[:, 0], o["threshold"]))
else:
    qs = [(0.90, 0.0145), (0.95, 0.0317), (0.975, 0.0607), (0.99, 0.1219), (0.995, thr), (0.999, 0.5917)]
qs.append((None, -np.inf))  # no gate
bq = []
for q, t in qs:
    f = mse >= t
    det = f & (pred == 1)
    tp = int((det & (y == 1)).sum()); fp = int((det & (y == 0)).sum())
    fn = int(((y == 1) & ~det).sum())
    bq.append({"quantile": "none" if q is None else q, "threshold": t,
               "forward_pct": 100 * f.mean(), "benign_forward_pct": 100 * f[y == 0].mean(),
               "recall_pct": 100 * tp / (tp + fn), "precision_pct": 100 * tp / max(tp + fp, 1),
               "tp": tp, "fn": fn, "fp": fp})
pd.DataFrame(bq).to_csv(os.path.join(OUT, "by_quantile.csv"), index=False, float_format="%.4f")
print(pc.to_string(index=False)); print(pd.DataFrame(bq).to_string(index=False))
