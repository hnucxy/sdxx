"""Compare fixed weights and benchmark batch-one CPU inference."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mindspore as ms
import numpy as np

from fashion_data import NAMES, download, load, patches, select
from model import FashionViT
from run_dirs import EXPERIMENTS, RESULTS, new_run
from train import configure, inputs, predict

CASES = [("full", 49, 0), ("center", 25, 0), ("energy", 25, 0),
         ("energy", 35, 0)] + [("random", 25, seed) for seed in (17, 29, 43)]
GRID_CASES = [("grid_edge", 25, 0), ("grid_energy", 25, 0)] + [
    ("grid_random", 25, seed) for seed in (17, 29, 43)]


def case_key(mode, k, seed):
    suffix = f"_s{seed}" if mode in ("random", "grid_random") else ""
    return f"{mode}{k}{suffix}"


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(model, images, mode, k, seed):
    # Each condition warms its compiled batch-one shape. Copying logits to
    # NumPy synchronizes execution before the timer stops.
    rng = np.random.default_rng(seed)
    times = []
    for index in list(range(30)) + list(range(len(images))):
        image = images[index:index + 1]
        start = perf_counter_ns()
        tensors = inputs(image, mode, k, rng)
        prepared = perf_counter_ns()
        model(*tensors).asnumpy().argmax(axis=1)
        finished = perf_counter_ns()
        times.append(((finished - start) / 1e6, (prepared - start) / 1e6,
                      (finished - prepared) / 1e6))
    return np.asarray(times[30:])


def group_summary(rows):
    summary = []
    for mode, k in dict.fromkeys((row["mode"], row["k"]) for row in rows):
        group = [row for row in rows if (row["mode"], row["k"]) == (mode, k)]
        result = dict(mode=mode, k=k, runs=len(group))
        for metric in ("accuracy", "macro_f1", "median_ms"):
            values = [row[metric] for row in group]
            result[metric] = np.mean(values)
            result[metric + "_sd"] = np.std(values, ddof=1) if len(group) > 1 else 0
        summary.append(result)
    return summary


def plot_figures(out, history_path, images, labels, predictions, matrices, model):
    with history_path.open() as file:
        history = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for rate in dict.fromkeys(row["learning_rate"] for row in history):
        rows = [row for row in history if row["learning_rate"] == rate]
        for ax, key in zip(axes, ["train_loss", "validation_accuracy"]):
            points = [row for row in rows if row[key] != ""]
            ax.plot([int(row["epoch"]) for row in points], [float(row[key]) for row in points],
                    marker=".", label=rate)
            ax.set(xlabel="Epoch", ylabel=key.replace("_", " ").title())
            ax.legend(title="Learning rate")
    fig.savefig(out / "training.png", dpi=150)
    plt.close(fig)

    sparse_key = "grid_edge25" if "grid_edge25" in predictions else "energy25"
    keys = ["full49", sparse_key] if sparse_key in predictions else ["full49"]
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 5.5), constrained_layout=True)
    for ax, key in zip(np.atleast_1d(axes), keys):
        ax.imshow(matrices[key], cmap="Blues", vmin=0, vmax=1000)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=NAMES, yticklabels=NAMES,
               xlabel="Predicted", ylabel="Actual", title=key)
        ax.tick_params(axis="x", rotation=65)
        for (i, j), n in np.ndenumerate(matrices[key]):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=7,
                    color="white" if n > 550 else "black")
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)
    full = predictions["full49"]
    eligible = full == labels
    if sparse_key in predictions:
        eligible &= predictions[sparse_key] != labels
    cases = np.flatnonzero(eligible)
    shirts = cases[labels[cases] == 6]
    index = int(shirts[0] if len(shirts) else cases[0] if len(cases) else 0)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3), constrained_layout=True)
    examples = [CASES[0], CASES[4], CASES[1], CASES[2], CASES[3]]
    if sparse_key == "grid_edge25":
        examples = [CASES[0], CASES[4], ("grid_random", 25, 17),
                    ("grid_energy", 25, 0), ("grid_edge", 25, 0)]
    for ax, (mode, k, seed) in zip(axes, examples):
        # Consume the same per-image random stream as the stored predictions.
        batch = patches(images[index:index+1])
        rng = np.random.default_rng(seed)
        if mode in ("random", "grid_random"):
            rng.random((index, 49))
        blocks, ids = select(batch, mode, k, rng)
        kept = np.zeros(49, dtype=bool)
        kept[ids[0]] = True
        mask = kept.reshape(7, 7).repeat(4, axis=0).repeat(4, axis=1)
        display = np.repeat(images[index, :, :, None], 3, axis=2)
        display[~mask] = [116, 158, 185]
        key = case_key(mode, k, seed)
        if key in predictions:
            label = predictions[key][index]
        else:
            # Full-only metrics stay on full images. Predict the illustrated
            # sparse inputs on this single image using the same checkpoint.
            label = model(ms.Tensor(blocks), ms.Tensor(ids)).asnumpy()[0].argmax()
        ax.imshow(display, interpolation="nearest")
        ax.set_title(f"{mode} {k}\n{NAMES[label]}")
        ax.axis("off")
    fig.suptitle(f"Test image {index} | true: {NAMES[labels[index]]} | blue: removed")
    fig.savefig(out / "example.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--out", type=Path, default=RESULTS,
                        help="读取权重、划分和训练记录的目录，默认使用 results/")
    parser.add_argument("--output-root", type=Path,
                        help="评测输出根目录，默认在训练目录下，results/ 复测写入 experiments/")
    parser.add_argument("--threads", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--grid", action="store_true", help="额外比较网格锚点加轮廓、能量和随机补选")
    modes.add_argument("--full-only", action="store_true", help="只评估完整 49 块输入")
    args = parser.parse_args()
    source = args.source.resolve()
    for name in ("best.ckpt", "split.npz", "history.csv"):
        if not (source / name).is_file():
            parser.error(f"缺少评测输入 {source / name}")
    parent = EXPERIMENTS if source == RESULTS else source
    out = new_run(args.output_root or parent, "eval")
    configure(args.threads)
    download()
    config_path = source / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    model = FashionViT(config.get("stem", "linear"))
    missing, unused = ms.load_param_into_net(model, ms.load_checkpoint(str(source / "best.ckpt")),
                                              strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unused}")
    model.set_train(False)
    # Both K values were specified in advance. Report validation results before
    # opening the official test split; test accuracy never chooses the weights.
    train_images, train_labels = load("train")
    with np.load(source / "split.npz") as saved:
        val_ids = saved["validation"]
    validation = []
    val_cases = [("full", 49, 0), ("energy", 25, 0), ("energy", 35, 0)]
    test_cases = CASES + GRID_CASES if args.grid else CASES
    if args.full_only:
        val_cases = test_cases = [CASES[0]]
    elif args.grid:
        val_cases = test_cases
    for mode, k, seed in val_cases:
        pred = predict(model, train_images[val_ids], mode, k, seed)
        validation.append(dict(mode=mode, k=k, seed=seed, accuracy=np.mean(pred == train_labels[val_ids])))
    write_rows(out / "validation.csv", validation)
    images, labels = load("t10k")
    speed_ids = np.random.default_rng(2026).choice(len(images), 300, replace=False)
    speed_images = images[speed_ids]
    predictions, matrices = {}, {}
    results, class_rows, timing_rows = [], [], []
    for mode, k, seed in test_cases:
        key = case_key(mode, k, seed)
        pred = predict(model, images, mode, k, seed)
        matrix = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
        actual, classified = matrix.sum(axis=1), matrix.sum(axis=0)
        f1 = 2 * matrix.diagonal() / np.maximum(1, actual + classified)
        times = benchmark(model, speed_images, mode, k, seed)
        predictions[key], matrices[key] = pred, matrix
        for i, name in enumerate(NAMES):
            class_rows.append(dict(condition=key, label=name, recall=matrix[i, i] / actual[i], f1=f1[i]))
        timing_rows.extend(dict(condition=key, test_index=i, ms=total,
                                prepare_ms=prepare, inference_ms=inference)
                           for i, (total, prepare, inference) in zip(speed_ids, times))
        row = dict(mode=mode, k=k, seed=seed, accuracy=float(np.mean(pred == labels)),
                   macro_f1=float(f1.mean()), median_ms=float(np.median(times[:, 0])))
        results.append(row)
        print(key, row, flush=True)

    write_rows(out / "test_runs.csv", results)
    write_rows(out / "summary.csv", group_summary(results))
    write_rows(out / "per_class.csv", class_rows)
    write_rows(out / "latency.csv", timing_rows)
    np.savez_compressed(out / "predictions.npz", actual=labels, **predictions)
    np.savez(out / "confusion.npz", **matrices)
    environment = dict(platform=platform.platform(), machine=platform.machine(), device="CPU",
                       threads=args.threads, mindspore=ms.__version__, numpy=np.__version__,
                       batch=1, warmup=30, timed_images=len(speed_ids))
    environment["source"] = str(source)
    (out / "benchmark.json").write_text(json.dumps(environment, indent=2))
    plot_figures(out, source / "history.csv", images, labels, predictions, matrices, model)


if __name__ == "__main__":
    main()
