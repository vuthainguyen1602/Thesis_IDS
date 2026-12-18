"""Experiment 13: recalibrate the decision threshold on the target domain.

Section 4.2.9 found cross-dataset F1 bimodal across runs because the target's
attack flows sit near the source forest's 0.5 threshold, and named target-side
threshold recalibration as the remedy without testing it. This script tests it.

For each seed and direction it fits exactly the ml_11 cross-dataset forest
(ml_11._fit: common leak-free features, StandardScaler, class-weighted RF
200 trees / depth 15) on the source training split, then scores the target:
  * a labelled calibration slice = the same 1% draw of the TARGET TRAINING
    split that ml_11's label-budget rows use (seed 42), never the test split;
  * the untouched target test split.
The threshold that maximises F1 on the slice is applied to the test split and
compared with the fixed 0.5. The forest itself is never retrained, so any gain
is the threshold alone.

    IDS_ALLOW_LOCAL_SPARK=1 IDS_XD_DIR_A=data IDS_XD_NAME_A=CICIDS2017 \
    IDS_XD_DIR_B=data_2018 IDS_XD_NAME_B=CSE-CIC-IDS2018 \
    python ml_13_target_threshold.py
Writes results/ml_13_target_threshold/target_threshold.csv
"""
import os

import numpy as np
import pandas as pd
from pyspark.ml.functions import vector_to_array
from sklearn.metrics import average_precision_score

import ml_11_cross_dataset_eval as xd
from shared_utils import create_spark_session, load_and_prepare_data

OUT_DIR = os.path.join("results", "ml_13_target_threshold")
os.makedirs(OUT_DIR, exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("IDS_TT_SEEDS", "101,202,303").split(",")]
CAL_FRAC = float(os.environ.get("IDS_TT_CAL_FRAC", "0.01"))


def scores(model, df):
    p = (model.transform(df)
         .select(vector_to_array("probability")[1].alias("p"), "label_binary")
         .toPandas())
    return p["p"].to_numpy(), p["label_binary"].to_numpy().astype(int)


def prf(p, y, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def best_threshold(p, y):
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 2001)))
    f1s = [prf(p, y, t)[0] for t in grid]
    i = int(np.argmax(f1s))
    return float(grid[i]), f1s[i]


def main():
    spark = create_spark_session("IDS_Exp13_TargetThreshold")
    _, trA, teA, fA = load_and_prepare_data(spark, data_dir=xd.DIR_A)
    _, trB, teB, fB = load_and_prepare_data(spark, data_dir=xd.DIR_B)
    common = [f for f in fA if f in set(fB)]
    keep = common + ["label_binary"]
    trA, teA, trB, teB = (d.select(keep) for d in (trA, teA, trB, teB))
    calA = trA.sample(withReplacement=False, fraction=CAL_FRAC, seed=42).cache()
    calB = trB.sample(withReplacement=False, fraction=CAL_FRAC, seed=42).cache()
    print(f"[INFO] common features: {len(common)}; calibration slices: "
          f"{calA.count():,} ({xd.NAME_A}) / {calB.count():,} ({xd.NAME_B})")

    rows = []
    for seed in SEEDS:
        xd.RF_SEED = seed
        for src, tgt, src_tr, tgt_cal, tgt_te in (
                (xd.NAME_A, xd.NAME_B, trA, calB, teB),
                (xd.NAME_B, xd.NAME_A, trB, calA, teA)):
            model = xd._fit(src_tr, common)
            pc, yc = scores(model, tgt_cal)
            pt, yt = scores(model, tgt_te)
            t_star, f1_cal = best_threshold(pc, yc)
            f1_05, p_05, r_05 = prf(pt, yt, 0.5)
            f1_t, p_t, r_t = prf(pt, yt, t_star)
            row = dict(seed=seed, train=src, test=tgt, cal_flows=len(yc),
                       auc_pr=average_precision_score(yt, pt),
                       f1_at_05=f1_05, precision_at_05=p_05, recall_at_05=r_05,
                       threshold=t_star, f1_on_slice=f1_cal,
                       f1_at_t=f1_t, precision_at_t=p_t, recall_at_t=r_t)
            rows.append(row)
            print(f"  seed {seed} {src}->{tgt}: AUC-PR {row['auc_pr']:.4f} | "
                  f"F1@0.5 {f1_05:.4f} -> F1@{t_star:.3f} {f1_t:.4f} "
                  f"(P {p_t:.3f} R {r_t:.3f})", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "target_threshold.csv"), index=False)
    spark.stop()


if __name__ == "__main__":
    main()
