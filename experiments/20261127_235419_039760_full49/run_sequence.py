"""Run the ordered full-input comparisons, reusing completed trials."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

suite = Path(__file__).resolve().parent
root = suite.parents[1]
os.chdir(root)
env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
defaults = dict(epochs=15, shift=0, flip=False, schedule="constant", stem="linear", seed=42)
rows = []

def execute(name, command):
    with (suite / (name + ".log")).open("a") as log:
        subprocess.run([sys.executable, "-u", *command], stdout=log, stderr=subprocess.STDOUT,
                       env=env, check=True)

def trial(name, **settings):
    cfg = dict(defaults, **settings)
    parent = suite / name
    out = None
    for folder in sorted(parent.glob("*_train"), reverse=True):
        if (folder / "history.csv").exists() and (folder / "best.ckpt").exists():
            with (folder / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            if len(history) == cfg["epochs"]:
                out = folder
                break
    if out is None:
        args = ["train.py", "--per-class", "5400", "--rates", "0.0003", "--split-seed", "42",
                "--output-root", str(parent)]
        for key, value in cfg.items():
            if key == "flip":
                if value:
                    args.append("--flip")
            else:
                args.extend(["--" + key, str(value)])
        execute(name, args)
        out = max(parent.glob("*_train"))
    score = json.loads((out / "best.json").read_text())
    rows.append(dict(name=name, **cfg, best_epoch=score["epoch"],
                     validation_accuracy=score["validation_accuracy"], run=str(out.relative_to(suite))))
    with (suite / "comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, score, flush=True)
    return cfg, score["validation_accuracy"], out

def compare(current, name, **changes):
    cfg = dict(current[0], **changes)
    alternative = trial(name, **cfg)
    return alternative if alternative[1] > current[1] else current

best = trial("baseline")
best = compare(best, "translation", shift=2)
best = compare(best, "horizontal_flip", flip=True)
augmented = best
best = compare(best, "constant30", epochs=30)
best = compare(best, "cosine30", epochs=30, schedule="cosine")
best = compare(best, "conv_stem", stem="conv")
(suite / "selected.json").write_text(json.dumps(dict(config=best[0], accuracy=best[1],
    run=str(best[2].relative_to(suite)), selection="full validation accuracy, retain incumbent on ties"), indent=2))
trial("seed43", **dict(best[0], seed=43))
if not list(best[2].glob("*_eval/summary.csv")):
    execute("final_test", ["evaluate.py", "--source", str(best[2]), "--full-only"])
