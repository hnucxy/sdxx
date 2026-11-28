import sys
from pathlib import Path
import numpy as np
import mindspore as ms
from mindspore import ops
from train import inputs, configure, make_train_step, warmup_cosine
from model import FashionViT
from fashion_data import load, split, augment
configure(1)
images, labels = load("train")
train, val = split(labels, 5400, 42)
assert np.array_equal(val, np.load("results/split.npz")["validation"])
assert len(np.unique(np.r_[train,val])) == len(images) == len(train)+len(val)
images = images[:4]
sr, fr = np.random.default_rng(42), np.random.default_rng(17)
shifted = augment(images, 2, True, sr, fr)
rows = np.random.default_rng(42).integers(0,5,(4,2))
flips = np.random.default_rng(17).random(4)<0.5
for i, (dy,dx) in enumerate(rows):
    ref = np.pad(images[i], 2)[dy:dy+28,dx:dx+28]
    assert np.array_equal(ref[:,::-1] if flips[i] else ref, shifted[i])
m = FashionViT("conv")
m.set_train(False)
full, ids = inputs(images)
sparse, kept = inputs(images, "center", 25)
masked = np.zeros_like(full.asnumpy())
masked[:, kept.asnumpy()[0]] = sparse.asnumpy()
a = m.embed(sparse, kept).asnumpy()
b = m.embed(ms.Tensor(masked), ids).asnumpy()[:, kept.asnumpy()[0]]
np.testing.assert_allclose(a, b, atol=1e-6)
assert m(full,ids).shape == m(sparse,kept).shape == (4,10)
lr = warmup_cosine(0.0003,30,2)
assert lr.shape == (60,) and np.isclose(lr.asnumpy()[-1], 0.000003)
m.set_train(True)
step = make_train_step(m,lr)
assert np.isfinite(step(full,ids,ms.Tensor(labels[:4])).asnumpy())
print("Split identity, augmentation, conv full/sparse embedding, schedule and training step verified.")
