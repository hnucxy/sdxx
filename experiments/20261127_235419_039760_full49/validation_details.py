import csv
import json
from pathlib import Path
import sys
import mindspore as ms
import numpy as np
from fashion_data import load
from train import configure, predict
from model import FashionViT
from evaluate import write_rows

suite = Path(__file__).resolve().parent
with (suite / "comparison.csv").open() as stream:
    rows = list(csv.DictReader(stream))
images, labels = load("train")
val = np.load("results/split.npz")["validation"]
images, labels = images[val], labels[val]
configure(4)
best = None
upper = [0, 2, 4, 6]
details = []
for row in rows:
    path = suite / row["run"]
    with np.load(path / "split.npz") as split:
        assert np.array_equal(split["validation"], val)
    model = FashionViT(row["stem"])
    missing, unused = ms.load_param_into_net(model, ms.load_checkpoint(str(path / "best.ckpt")), strict_load=True)
    assert not missing and not unused
    model.set_train(False)
    pred = predict(model, images)
    matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
    correct = pred == labels
    assert np.isclose(correct.mean(), float(row["validation_accuracy"]))
    previous = best if best is not None else correct
    improved = int((~previous & correct).sum())
    regressed = int((previous & ~correct).sum())
    if best is None or (correct.sum() > best.sum() and row["seed"] == "42"):
        best = correct
    sub = matrix[np.ix_(upper, upper)]
    details.append(dict(name=row["name"], correct=int(correct.sum()), validation_accuracy=float(correct.mean()),
                        shirt_recall=matrix[6,6] / matrix[6].sum(), upper_confusions=int(sub.sum() - sub.trace()),
                        previous_wrong_now_right=improved, previous_right_now_wrong=regressed))
    np.savez_compressed(path / "validation_predictions.npz", index=val, actual=labels, prediction=pred, confusion=matrix)
write_rows(suite / "validation_details.csv", details)
