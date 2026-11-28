"""Allocate a fresh, timestamped directory for each experiment."""
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"


@contextmanager
def v1_results():
    """Materialize the tagged baseline only while a legacy experiment uses it."""
    with TemporaryDirectory() as directory:
        source = Path(directory)
        for name in ("best.ckpt", "split.npz", "best.json"):
            data = subprocess.check_output(["git", "show", f"v1:results/{name}"], cwd=ROOT)
            (source / name).write_bytes(data)
        yield source


def new_run(parent, kind):
    parent = parent.resolve()
    if parent.is_relative_to(RESULTS):
        raise ValueError("results/ 保存最终模型和评测，请选择其他输出根目录")
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        path = parent / f"{stamp}_{kind}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        print(f"实验目录 {path}", flush=True)
        return path
