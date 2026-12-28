"""DE-DQN and DE-Rainbow Q-networks with NumPy/PyTorch-compatible weights and ES training."""

import numpy as np

from .world import FEAT_DIM


def project(prob, z, r, discount):
    """C51 categorical Bellman projection, including terminal transitions."""
    prob = np.asarray(prob, dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    r = np.asarray(r, dtype=np.float32)
    discount = np.asarray(discount, dtype=np.float32)
    v = np.clip(r[:, None] + discount[:, None] * z[None, :], z[0], z[-1])
    b = np.clip((v - z[0]) / (z[1] - z[0]), 0.0, len(z) - 1)
    lower = np.floor(b).astype(np.int64)
    upper = np.minimum(lower + 1, len(z) - 1)
    out = np.zeros_like(prob, dtype=np.float32)
    rows = np.arange(len(prob))[:, None]
    np.add.at(out, (rows, lower), prob * (1.0 - (b - lower)))
    np.add.at(out, (rows, upper), prob * (b - lower))
    return out


class Network:
    """Pure-NumPy Q-network matching PyTorch nn.Linear state_dict shapes (out, in)."""

    def __init__(self, kind, seed=0, dim=FEAT_DIM):
        if kind not in ("dqn", "rainbow"):
            raise ValueError(f"unknown method: {kind}")
        self.kind = kind
        self.rain = kind == "rainbow"
        self.dim = dim
        self.atoms = 11 if self.rain else 1
        self.z = np.linspace(-10.0, 40.0, self.atoms, dtype=np.float32)
        rng = np.random.default_rng(seed)
        if not self.rain:
            self.spec = [
                ("body.0.weight", (32, dim)),
                ("body.0.bias", (32,)),
                ("body.2.weight", (16, 32)),
                ("body.2.bias", (16,)),
                ("q.weight", (1, 16)),
                ("q.bias", (1,)),
            ]
            scale = 0.15
        else:
            self.spec = [
                ("body.0.weight", (48, dim)),
                ("body.0.bias", (48,)),
                ("body.2.weight", (24, 48)),
                ("body.2.bias", (24,)),
                ("adv.weight", (self.atoms, 24)),
                ("adv.bias", (self.atoms,)),
                ("value.0.weight", (16, 4)),
                ("value.0.bias", (16,)),
                ("value.2.weight", (self.atoms, 16)),
                ("value.2.bias", (self.atoms,)),
                ("skip.weight", (self.atoms, dim)),
            ]
            scale = 0.12
        self.sizes = [int(np.prod(shape)) for _, shape in self.spec]
        self.total = sum(self.sizes)
        self.theta = rng.normal(0.0, scale, self.total).astype(np.float32)

    def _unpack(self, theta=None):
        t = self.theta if theta is None else theta
        off = 0
        out = {}
        for (name, shape), sz in zip(self.spec, self.sizes):
            out[name] = t[off : off + sz].reshape(shape)
            off += sz
        return out

    def state_dict(self):
        d = {k: v.copy() for k, v in self._unpack().items()}
        if self.rain:
            d["z"] = self.z.copy()
        return d

    def load_state_dict(self, arrays):
        parts = []
        for name, shape in self.spec:
            if name not in arrays:
                raise ValueError(f"missing weight {name}")
            arr = np.asarray(arrays[name], dtype=np.float32)
            if arr.shape != shape:
                raise ValueError(f"shape mismatch for {name}: {arr.shape} != {shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"nonfinite weight {name}")
            parts.append(arr.reshape(-1))
        if self.rain and "z" in arrays:
            z = np.asarray(arrays["z"], dtype=np.float32)
            if z.shape != self.z.shape or not np.isfinite(z).all():
                raise ValueError("invalid support z")
            self.z = z.copy()
        self.theta = np.concatenate(parts).astype(np.float32, copy=True)
        return self

    def eval(self):
        return self

    def score(self, x, theta=None):
        p = self._unpack(theta)
        h1 = np.tanh(x @ p["body.0.weight"].T + p["body.0.bias"])
        h2 = np.tanh(h1 @ p["body.2.weight"].T + p["body.2.bias"])
        if not self.rain:
            return (h2 @ p["q.weight"].T + p["q.bias"]).squeeze(-1)
        adv = (
            h2 @ p["adv.weight"].T
            + p["adv.bias"]
            + x @ p["skip.weight"].T
        )
        adv = adv - adv.mean(axis=0, keepdims=True)
        st = x[0:1, 8:12]
        v = (
            np.tanh(st @ p["value.0.weight"].T + p["value.0.bias"])
            @ p["value.2.weight"].T
            + p["value.2.bias"]
        )
        logits = v + adv
        logits = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=-1, keepdims=True)
        return probs @ self.z

    def __call__(self, x):
        return self.score(x)


def to_torch(net):
    """Build an equivalent PyTorch nn.Module sharing exact state_dict keys and shapes."""
    import torch
    from torch import nn

    class TorchQNet(nn.Module):
        def __init__(self, kind, dim=FEAT_DIM):
            super().__init__()
            self.rain = kind == "rainbow"
            if not self.rain:
                self.body = nn.Sequential(
                    nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh()
                )
                self.q = nn.Linear(16, 1)
            else:
                self.body = nn.Sequential(
                    nn.Linear(dim, 48), nn.Tanh(), nn.Linear(48, 24), nn.Tanh()
                )
                self.adv = nn.Linear(24, 11)
                self.value = nn.Sequential(
                    nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 11)
                )
                self.skip = nn.Linear(dim, 11, bias=False)
                self.register_buffer("z", torch.linspace(-10.0, 40.0, 11))

        def forward(self, x):
            h = self.body(x)
            if not self.rain:
                return self.q(h).squeeze(-1)
            adv = self.adv(h) + self.skip(x)
            adv = adv - adv.mean(dim=-2, keepdim=True)
            v = self.value(x[..., :1, 8:12])
            probs = (v + adv).softmax(dim=-1)
            return (probs * self.z).sum(dim=-1)

    m = TorchQNet(net.kind, net.dim)
    m.load_state_dict({k: torch.from_numpy(v) for k, v in net.state_dict().items()})
    return m.eval()
