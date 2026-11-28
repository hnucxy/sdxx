"""Compare spatial coverage and energy ranking on the saved v1 validation split."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from evaluate import write_rows
from fashion_data import download, load
from model import FashionViT
from run_dirs import EXPERIMENTS, new_run, v1_results
from train import configure, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENTS)
    args = parser.parse_args()
    out = new_run(args.output_root, "v1_grid_validation")
    configure(4)
    download()
    images, labels = load("train")
    with v1_results() as source:
        with np.load(source / "split.npz") as split:
            indices = split["validation"]
        checkpoint = source / "best.ckpt"
        params = ms.load_checkpoint(str(checkpoint))
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    images, labels = images[indices], labels[indices]

    model = FashionViT()
    missing, unused = ms.load_param_into_net(model, params, strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unused}")
    model.set_train(False)
    config = dict(source="git:v1:results", checkpoint_sha256=digest,
                  split="validation", samples=len(labels), threads=4, mindspore=ms.__version__,
                  numpy=np.__version__, grid_rows_and_columns=[0, 2, 4, 6])
    (out / "config.json").write_text(json.dumps(config, indent=2))
    rows = []
    for mode in ("full", "energy", "grid_energy", "random", "grid_random"):
        k = 49 if mode == "full" else 25
        for seed in ((17, 29, 43) if "random" in mode else (0,)):
            pred = predict(model, images, mode, k, seed)
            matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
            f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
            rows.append(dict(mode=mode, k=k, seed=seed, accuracy=np.mean(pred == labels),
                             macro_f1=f1.mean(), predicted_bags=int(matrix[:, 8].sum()),
                             shirt_recall=matrix[6, 6] / matrix[6].sum()))
    write_rows(out / "validation.csv", rows)


if __name__ == "__main__":
    main()
