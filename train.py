"""Train on full inputs and select one checkpoint using validation accuracy."""
import argparse
import csv
import json
import time
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn

from fashion_data import augment, download, load, patches, select, split
from model import FashionViT
from run_dirs import EXPERIMENTS, new_run


def inputs(images, mode="full", k=49, rng=None):
    blocks, ids = select(patches(images), mode, k, rng)
    return ms.Tensor(blocks), ms.Tensor(ids)


def predict(model, images, mode="full", k=49, seed=0, batch=64):
    rng = np.random.default_rng(seed)
    outputs = []
    for start in range(0, len(images), batch):
        args = inputs(images[start:start + batch], mode, k, rng)
        outputs.append(model(*args).asnumpy().argmax(axis=1))
    return np.concatenate(outputs)


def configure(threads):
    ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU", runtime_num_threads=threads)


def warmup_cosine(peak, epochs, steps_per_epoch):
    total = epochs * steps_per_epoch
    warmup = min(2 * steps_per_epoch, total // 5)
    start = np.linspace(0, peak, warmup + 1)[1:]
    phase = np.linspace(0, np.pi, total - warmup)
    decay = peak * (0.01 + 0.99 * (1 + np.cos(phase)) / 2)
    return ms.Tensor(np.concatenate((start, decay)).astype(np.float32))


def make_train_step(model, rate):
    optimizer = nn.AdamWeightDecay(model.trainable_params(), learning_rate=rate, weight_decay=0.01)
    criterion = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")

    def loss_fn(blocks, ids, targets):
        return criterion(model(blocks, ids), targets)

    gradient = ms.value_and_grad(loss_fn, None, optimizer.parameters)

    @ms.jit
    def step(blocks, ids, targets):
        loss, grads = gradient(blocks, ids, targets)
        return ms.ops.depend(loss, optimizer(grads))

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.001, 0.0003])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, help="固定划分，独立改变训练种子")
    parser.add_argument("--shift", type=int, choices=range(3), default=0)
    parser.add_argument("--flip", action="store_true", help="训练时每图以 50%% 概率水平翻转")
    parser.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--stem", choices=("linear", "conv"), default="linear")
    parser.add_argument("--out", "--output-root", type=Path, default=EXPERIMENTS,
                        help="输出根目录，本次训练自动创建时间戳子目录")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or min(args.rates) <= 0:
        parser.error("epochs, threads and rates must be positive")
    configure(args.threads)
    download()
    images, labels = load("train")
    if args.split_seed is None:
        args.split_seed = args.seed
    train, val = split(labels, args.per_class, args.split_seed)
    args.out = new_run(args.out, "train")
    np.savez(args.out / "split.npz", train=train, validation=val)
    config = dict(vars(args), out=str(args.out), mindspore=ms.__version__, batch=64)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    best = -1
    with (args.out / "history.csv").open("w", newline="") as file:
        history = csv.writer(file)
        history.writerow(["learning_rate", "epoch", "train_loss", "validation_accuracy", "seconds"])
        for rate in args.rates:
            ms.set_seed(args.seed)
            rng = np.random.default_rng(args.seed)
            shift_rng, flip_rng = [np.random.default_rng(s)
                                   for s in np.random.SeedSequence(args.seed).spawn(2)]
            model = FashionViT(args.stem)
            lr = warmup_cosine(rate, args.epochs, (len(train) + 63) // 64) if args.schedule == "cosine" else rate
            step = make_train_step(model, lr)

            for epoch in range(1, args.epochs + 1):
                model.set_train(True)
                start = time.perf_counter()
                total_loss = 0.0
                order = rng.permutation(train)
                for offset in range(0, len(order), 64):
                    indices = order[offset:offset + 64]
                    batch = augment(images[indices], args.shift, args.flip, shift_rng, flip_rng)
                    loss = step(*inputs(batch), ms.Tensor(labels[indices]))
                    total_loss += float(loss.asnumpy()) * len(indices)
                model.set_train(False)
                accuracy = float(np.mean(predict(model, images[val]) == labels[val]))
                row = [rate, epoch, total_loss / len(order), accuracy, time.perf_counter() - start]
                history.writerow(row)
                file.flush()
                print("lr=%g epoch=%d loss=%.4f val=%.4f seconds=%.1f" % tuple(row), flush=True)
                if accuracy > best:
                    best = accuracy
                    temp = args.out / "staging.ckpt"
                    ms.save_checkpoint(model, str(temp))
                    temp.replace(args.out / "best.ckpt")
                    winner = dict(rate=rate, epoch=epoch, validation_accuracy=accuracy)
                    (args.out / "best.json").write_text(json.dumps(winner, indent=2))


if __name__ == "__main__":
    main()
