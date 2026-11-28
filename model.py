"""Two pre-norm Transformer blocks with learned absolute positions."""
import mindspore as ms
from mindspore import nn, ops
from mindspore.common.initializer import Normal, initializer


class Encoder(nn.Cell):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm((64,))
        self.qkv = nn.Dense(64, 192)
        self.out = nn.Dense(64, 64)
        self.norm2 = nn.LayerNorm((64,))
        self.mlp = nn.SequentialCell(nn.Dense(64, 128), nn.GELU(), nn.Dense(128, 64))

    def construct(self, x):
        batch, length, _ = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, 4, 16)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        weights = ops.softmax(ops.matmul(q, k.swapaxes(-1, -2)) * 0.25, axis=-1)
        features = ops.matmul(weights, v).transpose(0, 2, 1, 3).reshape(batch, length, 64)
        x = x + self.out(features)
        return x + self.mlp(self.norm2(x))


class ConvStem(nn.Cell):
    def __init__(self):
        super().__init__()
        self.layers = nn.SequentialCell(
            nn.Conv2d(1, 32, 3, stride=2, pad_mode="pad", padding=1, has_bias=True),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, pad_mode="pad", padding=1, has_bias=True),
        )

    def construct(self, blocks, ids):
        # select() emits retained blocks in raster order. For sparse inputs
        # reconstruct only the visible pixels before applying the convolutions.
        batch, length, _ = blocks.shape
        if length < 49:
            block_ids = ops.tile(ids[:, :, None], (1, 1, 16))
            canvas = ops.zeros((batch, 49, 16), blocks.dtype)
            blocks = ops.tensor_scatter_elements(canvas, block_ids, blocks, axis=1)
        image = blocks.reshape(batch, 7, 7, 4, 4).transpose(0, 1, 3, 2, 4)
        features = self.layers(image.reshape(batch, 1, 28, 28))
        tokens = features.reshape(batch, 64, 49).transpose(0, 2, 1)
        if length < 49:
            tokens = ops.gather_elements(tokens, 1, ops.tile(ids[:, :, None], (1, 1, 64)))
        return tokens


class FashionViT(nn.Cell):
    def __init__(self, stem="linear"):
        super().__init__()
        if stem not in ("linear", "conv"):
            raise ValueError(f"Unknown stem: {stem}")
        self.conv_stem = stem == "conv"
        self.embed = ConvStem() if self.conv_stem else nn.Dense(16, 64)
        self.position = ms.Parameter(initializer(Normal(0.02), (49, 64)), name="position")
        self.cls = ms.Parameter(initializer(Normal(0.02), (1, 1, 64)), name="cls")
        self.encoder = nn.SequentialCell(Encoder(), Encoder())
        self.norm = nn.LayerNorm((64,))
        self.head = nn.Dense(64, 10)

    def construct(self, blocks, ids):
        embedded = self.embed(blocks, ids) if self.conv_stem else self.embed(blocks)
        tokens = embedded + ops.gather(self.position, ids, 0)
        cls = ops.tile(self.cls, (blocks.shape[0], 1, 1))
        hidden = self.encoder(ops.concat((cls, tokens), axis=1))
        return self.head(self.norm(hidden[:, 0]))
