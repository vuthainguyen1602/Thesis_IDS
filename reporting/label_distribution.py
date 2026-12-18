"""Per-class label counts of the committed CICIDS2017 train/test split.

Source for the label-distribution table in thesis Section 3 (requested by the
defense committee). Reads only the label columns of data/{train,test}_data.parquet,
the split every reported result uses, and writes
results/ml_00_prepare/cicids2017_label_distribution.csv.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("IDS_DATA_DIR", os.path.join(ROOT, "data"))
OUT = os.path.join(ROOT, "results", "ml_00_prepare", "cicids2017_label_distribution.csv")

cols = ["label", "label_binary"]
tr = pd.read_parquet(os.path.join(DATA, "train_data.parquet"), columns=cols)
te = pd.read_parquet(os.path.join(DATA, "test_data.parquet"), columns=cols)
# The original CSVs spell "Web Attack – X" with a Windows-1252 dash that decodes
# to U+FFFD; normalise it so the table reads cleanly.
for df in (tr, te):
    df["label"] = df["label"].str.replace("\ufffd", "-", regex=False)

d = pd.DataFrame({"train": tr.label.value_counts(), "test": te.label.value_counts()})
d = d.fillna(0).astype(int)
d["total"] = d.train + d.test
d["binary"] = ["Benign" if c == "BENIGN" else "Attack" for c in d.index]
d = d.sort_values("total", ascending=False)
d["pct_total"] = (100 * d.total / d.total.sum()).round(4)
d.index.name = "class"
d.to_csv(OUT)
print(d.to_string())
print("rows:", len(tr), len(te), "attack:", int(tr.label_binary.sum()), int(te.label_binary.sum()))
