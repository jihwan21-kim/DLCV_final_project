"""Estimate a game's positive-review share from its raw Steam header and metadata."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from features import model_pixels
from train import Regressor, transform

ROOT = Path(__file__).resolve().parents[1]


def infer(header, metadata, checkpoints):
    info = json.loads(metadata.read_text(encoding="utf-8"))
    frame = pd.DataFrame([{"developers": info.get("developers", []),
                           "genres": info.get("genres", []), "price": info.get("price")}])
    for name in ("developers", "genres"):
        if not isinstance(frame.at[0,name], list):
            raise ValueError(f"{name} must be a JSON list of names")
    if info.get("price") is not None and float(info["price"]) < 0:
        raise ValueError("Price must be nonnegative")
    print(f"Game: {info.get('name', header.name)}", flush=True)
    with Image.open(header) as source:
        rgb = source.convert("RGB")
        pixels = model_pixels(rgb).permute(2,0,1).float().unsqueeze(0) / 255
    print(f"Header: {rgb.width} x {rgb.height} RGB -> 224 x 224 padded", flush=True)
    price = "missing" if info.get("price") is None else f"${info['price']:.2f}"
    print("Metadata: "+", ".join(info.get("developers",[]))+" / "+", ".join(info.get("genres",[]))+" / "+price, flush=True)
    enc = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    enc.fc = torch.nn.Identity()
    enc.eval()
    with torch.inference_mode():
        mean = torch.tensor([.485,.456,.406]).view(1,3,1,1)
        std = torch.tensor([.229,.224,.225]).view(1,3,1,1)
        embedding = enc((pixels-mean)/std).numpy()
        print(f"Frozen ResNet18: {embedding.shape[1]} visual features", flush=True)
        config = json.loads((checkpoints/"preprocessing.json").read_text())
        inputs = transform(frame,embedding,config)
        predictions = {}
        for key,label in [("M1","Metadata only"),("M2","Cover only"),("M5","Metadata + cover")]:
            ck = torch.load(checkpoints/f"{key}.pt",map_location="cpu",weights_only=True)
            model = Regressor(ck["variant"],ck["dims"])
            model.load_state_dict(ck["state"])
            model.eval()
            predictions[key] = model(inputs,torch.tensor([0])).item()
            print(f"{label:18} {predictions[key]:5.1f}% positive", flush=True)
    return predictions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument("--example",choices=["guardians","the_test"])
    src.add_argument("--header",type=Path)
    p.add_argument("--metadata",type=Path,help="JSON containing developers, genres, price and optional name")
    p.add_argument("--checkpoints",type=Path,default=ROOT/"results/split_1000_s4908")
    p.add_argument("--compare",action="store_true",help="Reveal the held-out label after prediction for a bundled example")
    args = p.parse_args()
    if args.example:
        if args.metadata:p.error("--metadata accompanies --header")
        example=ROOT/"examples"/args.example
        args.header,args.metadata=example/"header.jpg",example/"metadata.json"
    elif not args.metadata or args.compare:
        p.error("--header needs --metadata; --compare requires a bundled example")
    result=infer(args.header,args.metadata,args.checkpoints)
    if args.compare:
        observation=json.loads((example/"observed.json").read_text())
        print(f"Observed (evaluation only): {observation['actual']:.1f}% of {observation['reviews']:,} reviews",flush=True)
