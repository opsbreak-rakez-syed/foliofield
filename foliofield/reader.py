"""Inference-only Reader V4 adapter. See SOURCES.md for model provenance."""
from pathlib import Path
from hashlib import sha256
import torch
from torch.nn import functional as F

MODEL_URL = "https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth"
DIGEST = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"


def verify(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 ** 2), b""):
            h.update(block)
    if h.hexdigest() != DIGEST:
        raise ValueError(f"Reader V4 SHA256 mismatch in {path}")


def fetch(path):
    import requests
    path = Path(path)
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with requests.get(MODEL_URL, timeout=120, stream=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for block in r.iter_content(1024 ** 2):
                f.write(block)
    verify(tmp)
    tmp.replace(path)


def normalize(patches):
    """Per-ribbon normalization, independent of the composition of the batch."""
    flat = patches.flatten(1)
    # Order statistics avoid sorting the entire ribbon on the GPU.
    n = flat.shape[1]
    low = flat.kthvalue(max(1, round(0.01 * n)), dim=1, keepdim=True).values
    high = flat.kthvalue(max(1, round(0.99 * n)), dim=1, keepdim=True).values
    safe = flat.clamp(low, high)
    delta = safe - safe.median(dim=1, keepdim=True).values
    scale = delta.abs().median(dim=1, keepdim=True).values * 1.4826
    scale = torch.where(scale > 1e-6, scale, flat.std(dim=1, keepdim=True).clamp_min(1e-6))
    return (delta / scale).view_as(patches)


class Reader:
    """Run the fixed checkpoint with plain PyTorch operators, without a training framework."""

    def __init__(self, path, device="cpu"):
        verify(path)
        payload = torch.load(path, weights_only=True, map_location="cpu")
        self.device = torch.device(device)
        self.weights = {key: t.to(self.device) for key, t in payload["model"].items()
                        if ".all_modules." not in key}
        self.blocks = payload["config"]["model_config"]["n_blocks_per_stage"]

    @torch.inference_mode()
    def logits(self, x):
        if x.ndim != 4 or x.shape[1] != 17 or any(k % 32 or k < 64 for k in x.shape[-2:]):
            raise ValueError("Reader expects B x 17 x H x W with H and W multiples of 32, at least 64")
        w = self.weights

        def args(prefix):
            return w[prefix + ".weight"], w.get(prefix + ".bias")

        def norm(x, name):
            gain, bias = args(name)
            return F.instance_norm(x, weight=gain, bias=bias)

        def block(x, name, stride=1):
            kernel, bias = args(name + ".conv")
            z = F.conv2d(x, kernel, bias, stride=stride, padding=kernel.shape[-1] // 2)
            return norm(z, name + ".norm")

        f = x[:, None]
        for i in (0, 3):
            name = "depth_fusion.features."
            f = F.conv3d(f, *args(name + str(i)), padding=1)
            f = F.leaky_relu(norm(f, name + str(i + 1)))
        att = F.conv3d(f, *args("depth_fusion.attention_logits")).softmax(2)
        x = torch.cat(((att * f).sum(2), f.amax(2)), 1)
        enc = "network.shared_encoder."
        x = F.leaky_relu(block(x, enc + "stem.convs.0"))
        saved = []
        for stage, count in enumerate(self.blocks):
            for index in range(count):
                name = f"{enc}stages.{stage}.blocks.{index}."
                down = stage > 0 and index == 0
                skip = F.avg_pool2d(x, 2) if down else x
                if name + "skip.1.conv.weight" in w:
                    skip = block(skip, name + "skip.1")
                x = F.leaky_relu(block(x, name + "conv1", 2 if down else 1))
                x = F.leaky_relu(skip + block(x, name + "conv2"))
            saved.append(x)
        dec = "network.shared_decoder."
        for i, skip in enumerate(saved[-2::-1]):
            x = F.conv_transpose2d(x, *args(dec + f"transpconvs.{i}"), stride=2)
            x = F.leaky_relu(block(torch.cat((x, skip), 1), dec + f"stages.{i}.convs.0"))
        return F.conv2d(x, *args("network.task_heads.ink"))[:, 0]

    @torch.inference_mode()
    def __call__(self, ribbons):
        x = torch.as_tensor(ribbons, device=self.device, dtype=torch.float32)
        return self.logits(normalize(x)).sigmoid().cpu().numpy()


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description="Fetch the pinned Reader V4 checkpoint.")
    cli.add_argument("weights", nargs="?", default="reader-v4.pth")
    args = cli.parse_args()
    fetch(args.weights)
    print(f"Verified {DIGEST}")
