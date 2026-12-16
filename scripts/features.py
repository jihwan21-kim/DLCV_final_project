"""Extract frozen ImageNet ResNet18 embeddings and 64-bit DCT perceptual hashes."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.fft import dctn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


def model_pixels(rgb):
    pad = ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BILINEAR, color=(124, 116, 104))
    return torch.from_numpy(np.array(pad))


class Headers(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        small = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        coeff = dctn(np.asarray(small, dtype=float), type=2, norm="ortho")[:8, :8]
        bits = coeff > np.median(coeff.ravel()[1:])
        phash = np.packbits(bits).tobytes().hex()
        return int(path.stem), model_pixels(rgb), phash


def extract(root, device="cpu", threads=4, stream=False):
    torch.set_num_threads(threads)
    torch.manual_seed(4908)
    encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    encoder.fc = torch.nn.Identity()
    encoder.eval().to(device=device, memory_format=torch.channels_last)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    parts = root / "embedding_parts"
    parts.mkdir(exist_ok=True)
    seen = set()
    for f in parts.glob("*.npz"):
        with np.load(f) as old:
            seen.update(old["app_id"].tolist())
    with torch.inference_mode():
        while True:
            complete = (root / "image_audit.csv").exists()
            paths = sorted((p for p in (root / "images").glob("*.jpg") if int(p.stem) not in seen),
                           key=lambda p: int(p.stem))[:640]
            if len(paths) < 64 and stream and not complete:
                time.sleep(3)
                continue
            if not paths:
                break
            ids, features, hashes = [], [], []
            loader = DataLoader(Headers(paths), batch_size=32, num_workers=0)
            for app_id, pixels, phash in loader:
                x = pixels.to(device).permute(0, 3, 1, 2).float().div_(255)
                result = encoder((x - mean) / std).cpu().numpy()
                features.append(result)
                ids.extend(app_id.tolist())
                hashes.extend(phash)
            tmp = parts / f"batch-{len(seen):07d}.tmp.npz"
            out = parts / f"batch-{len(seen):07d}.npz"
            np.savez(tmp, app_id=np.array(ids), features=np.concatenate(features), phash=np.array(hashes))
            tmp.replace(out)
            seen.update(ids)
            print(f"Encoded {len(seen)} headers", flush=True)
    arrays = []
    for p in sorted(parts.glob("batch-*.npz")):
        with np.load(p) as data:
            arrays.append({k: data[k] for k in data.files})
    merged = {k: np.concatenate([a[k] for a in arrays]) for k in ("app_id", "features", "phash")}
    order = np.argsort(merged["app_id"])
    np.savez_compressed(root / "embeddings.npz", **{k: v[order] for k, v in merged.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from filelock import FileLock
    with FileLock(str(args.data / "extract.lock")):
        extract(args.data, args.device, args.threads, args.stream)

