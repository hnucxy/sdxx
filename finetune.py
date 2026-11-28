"""Paired full-input and mixed-input fine-tuning from the archived v1 weights."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import mindspore as ms
import numpy as np

from fashion_data import download, load
from model import FashionViT
from run_dirs import EXPERIMENTS, new_run, v1_results
from train import configure, inputs, make_train_step, predict


def validation(model, images, labels):
    model.set_train(False)
    full = predict(model, images)
    edge = predict(model, images, "grid_edge", 25)
    matrix = np.bincount(labels * 10 + edge, minlength=100).reshape(10, 10)
    f1 = 2 * matrix.diagonal() / np.maximum(1, matrix.sum(axis=0) + matrix.sum(axis=1))
    return dict(validation_accuracy=float(np.mean(full == labels)),
                edge_accuracy=float(np.mean(edge == labels)), edge_macro_f1=float(f1.mean()))


def train_arm(args, source, parent, arm, images, labels, train, val, min_full):
    out = new_run(parent, arm)
    checkpoint = source / "best.ckpt"
    shutil.copyfile(source / "split.npz", out / "split.npz")
    config = dict(version="v2", arm=arm, source="git:v1:results/best.ckpt",
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  seed=args.seed, epochs=args.epochs, learning_rate=args.rate, threads=args.threads,
                  batch=64, optimizer="AdamW", weight_decay=0.01, mindspore=ms.__version__,
                  sparse_batch_probability=0.5 if arm == "mixed" else 0.0,
                  minimum_full_accuracy=min_full, selection_metric="grid_edge25_validation_macro_f1")
    (out / "config.json").write_text(json.dumps(config, indent=2))
    ms.set_seed(args.seed)
    order_seed, mask_seed = np.random.SeedSequence(args.seed).spawn(2)
    order_rng = np.random.default_rng(order_seed)
    mask_rng = np.random.default_rng(mask_seed)
    model = FashionViT()
    missing, unused = ms.load_param_into_net(model, ms.load_checkpoint(str(checkpoint)), strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unused}")
    step = make_train_step(model, args.rate)
    val_images, val_labels = images[val], labels[val]
    best_f1 = -1
    columns = ["epoch", "learning_rate", "train_loss", "full_batches", "sparse_batches",
               "validation_accuracy", "edge_accuracy", "edge_macro_f1"]
    with (out / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for epoch in range(args.epochs + 1):
            loss_sum = 0.0
            full_batches = sparse_batches = 0
            if epoch:
                model.set_train(True)
                order = order_rng.permutation(train)
                for start in range(0, len(order), 64):
                    ids = order[start:start + 64]
                    sparse = arm == "mixed" and mask_rng.random() < 0.5
                    if sparse:
                        tensors = inputs(images[ids], "random", 25, mask_rng)
                        sparse_batches += 1
                    else:
                        tensors = inputs(images[ids])
                        full_batches += 1
                    loss = step(*tensors, ms.Tensor(labels[ids]))
                    loss_sum += float(loss.asnumpy()) * len(ids)
            metrics = validation(model, val_images, val_labels)
            writer.writerow(dict(epoch=epoch, learning_rate=args.rate,
                                 train_loss=loss_sum / len(train) if epoch else "",
                                 full_batches=full_batches, sparse_batches=sparse_batches, **metrics))
            stream.flush()
            print(f"{arm} epoch={epoch} full={metrics['validation_accuracy']:.4f} "
                  f"edge25_F1={metrics['edge_macro_f1']:.4f}", flush=True)
            if metrics["validation_accuracy"] >= min_full and metrics["edge_macro_f1"] > best_f1:
                best_f1 = metrics["edge_macro_f1"]
                staging = out / "staging.ckpt"
                ms.save_checkpoint(model, str(staging))
                staging.replace(out / "best.ckpt")
                (out / "best.json").write_text(json.dumps(dict(epoch=epoch, **metrics), indent=2))
    if best_f1 < 0:
        raise RuntimeError(f"No checkpoint met the v1 validation threshold in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENTS)
    args = parser.parse_args()
    if min(args.epochs, args.rate, args.threads) <= 0 or args.seed < 0:
        parser.error("epochs, rate and threads must be positive; seed must be nonnegative")
    configure(args.threads)
    download()
    images, labels = load("train")
    with v1_results() as source:
        with np.load(source / "split.npz") as split:
            train, val = split["train"], split["validation"]
        min_full = json.loads((source / "best.json").read_text())["validation_accuracy"] - 0.01
        parent = new_run(args.output_root, "v2_finetune")
        for arm in ("full", "mixed"):
            train_arm(args, source, parent, arm, images, labels, train, val, min_full)


if __name__ == "__main__":
    main()
