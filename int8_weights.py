"""Portable symmetric INT8 storage. Inference uses the original float kernels."""
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save

FORMAT = "int8_symmetric_per_output_channel_fp16_scale"
FP16 = "kivmo-tts-v2.safetensors"
INT8 = "kivmo-tts-v2-int8.safetensors"


def default_model(int8=False):
    directory = Path(__file__).resolve().parent
    if int8 or (not (directory / FP16).is_file() and (directory / INT8).is_file()):
        return directory / INT8
    return directory / FP16


def read_weights(f, prefix):
    mode = f.metadata().get("quantization")
    if mode not in (None, FORMAT):
        raise ValueError(f"Unsupported weight format: {mode}")
    weights = {}
    keys = {k for k in f.keys() if k.startswith(prefix)}
    used = set()
    for key in sorted(keys):
        if mode and key.endswith(".scale") and key[:-6] in keys:
            continue
        x = f.get_tensor(key)
        used.add(key)
        if mode and x.ndim >= 2:
            name = key + ".scale"
            if name not in keys or x.dtype != torch.int8:
                raise ValueError(f"Invalid INT8 tensor: {key}")
            scale = f.get_tensor(name)
            if (scale.shape != (x.size(0),) or scale.dtype != torch.float16
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError(f"Invalid scale: {name}")
            used.add(name)
            x = x.float() * scale.float().view(-1, *([1] * (x.ndim - 1)))
        elif x.dtype != torch.float16:
            raise ValueError(f"Expected FP16 tensor: {key}")
        weights[key[len(prefix):]] = x
    if keys != used:
        raise ValueError(f"Unused quantization scales: {sorted(keys - used)}")
    return weights


def convert(source, destination):
    tensors = {}
    with safe_open(str(source), framework="numpy") as f:
        meta = f.metadata()
        if meta.get("arch") != "Serena100-J" or "quantization" in meta:
            raise ValueError("Expected the original kivmo-tts FP16 checkpoint")
        for key in f.keys():
            t = f.get_tensor(key)
            if t.dtype != np.float16 or t.ndim < 2:
                tensors[key] = t
                continue
            x = t.astype(np.float32).reshape(t.shape[0], -1)
            scale = np.maximum(np.max(np.abs(x), axis=1) / 127., 2.**-24).astype(np.float16)
            if not np.isfinite(scale).all():
                raise ValueError(f"Non-finite values in {key}")
            q = np.rint(x / scale[:, None].astype(np.float32)).clip(-127, 127)
            tensors[key] = q.astype(np.int8).reshape(t.shape)
            tensors[key + ".scale"] = scale
    meta["quantization"] = FORMAT
    data = save(tensors, metadata=meta)
    with open(destination, "xb") as out:
        out.write(data)
    print(f"{destination}: {len(data):,} bytes")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create INT8 weights from the original FP16 checkpoint.")
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name(FP16))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name(INT8))
    args = parser.parse_args()
    convert(args.source, args.out)
