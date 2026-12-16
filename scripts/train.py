"""Train all prespecified variants; save per-game predictions, checkpoints and diagnostics."""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from splits import SEED, devkeys

VARIANTS = {"M1": ("dev","info"), "M2": ("art",), "M3": ("art","dev"),
            "M4": ("art","info"), "M5": ("art","dev","info"), "D1": ("dev",)}
LABELS = {"B0":"Training mean","M1":"Developer, genre, price","M2":"Cover only","M3":"Cover and developer",
          "M4":"Cover, genre, price","M5":"Cover, developer, genre, price","D1":"Developer only"}
torch.set_num_threads(2)


def fit_transformer(frame, emb, tr):
    train = frame.iloc[tr]
    developers = Counter(d for row in train.developers for d in devkeys(row))
    genres = sorted(set(g for row in train.genres for g in row))
    prices = np.log1p(train.price.dropna().to_numpy())
    return {"developers": sorted(k for k,v in developers.items() if v >= 3), "genres":genres,
            "price_mean":float(prices.mean()) if len(prices) else 0.,
            "price_scale":max(float(prices.std()), 1e-6) if len(prices) else 1.,
            "art_mean":emb[tr].mean(0).tolist(), "art_scale":emb[tr].std(0).clip(.05).tolist()}


def transform(frame, emb, conf):
    dev = {v:i+1 for i,v in enumerate(conf["developers"])}
    genre = {v:i for i,v in enumerate(conf["genres"])}
    d = np.zeros((len(frame),len(dev)+1),np.float32)
    info = np.zeros((len(frame),len(genre)+3),np.float32)
    for i,row in enumerate(frame.itertuples()):
        names = devkeys(row.developers)
        indices = [dev.get(n,0) for n in names] or [0]
        for j in indices:
            d[i,j] += 1 / len(indices)
        for g in row.genres:
            if g in genre:
                info[i,genre[g]] = 1.
        info[i,-3] = not any(g in genre for g in row.genres)
        if pd.isna(row.price):
            info[i,-1] = 1.
        else:
            info[i,-2] = (np.log1p(row.price)-conf["price_mean"])/conf["price_scale"]
    art = (emb-np.asarray(conf["art_mean"],np.float32))/np.asarray(conf["art_scale"],np.float32)
    return {k:torch.as_tensor(v,dtype=torch.float32) for k,v in {"art":art,"dev":d,"info":info}.items()}


class Regressor(nn.Module):
    def __init__(self, variant, dims):
        super().__init__()
        self.keys = VARIANTS[variant]
        self.encoders = nn.ModuleDict()
        widths = []
        for key in self.keys:
            if key == "art":
                self.encoders[key] = nn.Sequential(nn.Linear(dims[key],32), nn.ReLU(), nn.Dropout(.15))
                widths.append(32)
            elif key == "dev":
                self.encoders[key] = nn.Linear(dims[key],16,bias=False)
                widths.append(16)
            else:
                self.encoders[key] = nn.Identity()
                widths.append(dims[key])
        self.head = nn.Sequential(nn.Linear(sum(widths),64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1))

    def forward(self, x, idx):
        values = torch.cat([self.encoders[key](x[key][idx]) for key in self.keys],1)
        return 100 * self.head(values).squeeze(1).sigmoid()


def fit(variant, x, target, tr, va, seed):
    torch.manual_seed(seed)
    dims = {k:v.shape[1] for k,v in x.items()}
    model = Regressor(variant,dims)
    start = (target[tr].median()/100).clamp(.01,.99)
    with torch.no_grad():
        model.head[-1].bias.fill_(float(torch.logit(start)))
    loss = nn.HuberLoss(delta=5.)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    order = torch.Generator().manual_seed(seed)
    best, best_epoch, state, history = np.inf, 0, None, []
    for epoch in range(1,81):
        model.train()
        for idx in tr[torch.randperm(len(tr),generator=order)].split(128):
            opt.zero_grad()
            value = loss(model(x,idx),target[idx])
            value.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            mae = (model(x,va)-target[va]).abs().mean().item()
        history.append(mae)
        if mae < best-1e-5:
            best, best_epoch, state = mae, epoch, copy.deepcopy(model.state_dict())
        if epoch-best_epoch >= 10:
            break
    model.load_state_dict(state)
    model.eval()
    return model, best_epoch, history, dims


def metrics(y,p):
    err = np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    return {"mae":float(np.abs(err).mean()),"rmse":float(np.sqrt((err**2).mean()))}


def interval(v,seed=SEED):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(20):
        idx = rng.integers(len(v),size=(100,len(v)))
        draws.extend(v[idx].mean(1))
    return [float(x) for x in np.percentile(draws,[2.5,97.5])]


def run(root, out, threshold, split, variants, seed):
    a = pd.read_json(root/"games.jsonl",lines=True)
    with np.load(root/"embeddings.npz") as z:
        frame = a[a.reviews>=threshold].sort_values("app_id").reset_index(drop=True)
        idx = pd.Index(z["app_id"]).get_indexer(frame.app_id)
        assert idx.min() >= 0
        emb = z["features"][idx]
    folder = out / f"{split}_{threshold}_s{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    which = lambda name: torch.tensor(np.flatnonzero(frame[split].to_numpy()==name))
    tr,va,te = [which(s) for s in ("train","validation","test")]
    conf = fit_transformer(frame,emb,tr.numpy())
    (folder/"preprocessing.json").write_text(json.dumps(conf))
    x = transform(frame,emb,conf)
    y = torch.tensor(frame.actual.to_numpy(),dtype=torch.float32)
    test = frame.iloc[te.numpy()][["app_id","name","actual","price","genres","developers","reviews","art_group"]].copy()
    baseline = float(frame.iloc[tr.numpy()].actual.mean())
    test["B0"] = baseline
    (folder/"baseline.json").write_text(json.dumps({"mean":baseline}))
    stats = [dict(model="B0",n=len(te),best_epoch=0,val_mae=float((y[va]-baseline).abs().mean()),
                  **metrics(test.actual,test.B0))]
    curves = []
    shuffles = []
    for variant in variants:
        model,epoch,history,dims = fit(variant,x,y,tr,va,seed)
        with torch.no_grad():
            pred = model(x,te).numpy()
            test[variant] = pred
            if variant in ("M2","M5"):
                selected = {k:v[te] for k,v in x.items() if k in VARIANTS[variant]}
                indices = torch.arange(len(te))
                rng = np.random.default_rng(seed)
                for k in range(50):
                    # A random cyclic reassignment in permuted order: no self-pair.
                    order = rng.permutation(len(te))
                    source = np.empty(len(te),int)
                    source[order] = np.roll(order,1)
                    altered = dict(selected,art=selected["art"][source])
                    shuffled = model(altered,indices).numpy()
                    shuffles.append(dict(model=variant,draw=k,**metrics(test.actual,shuffled)))
        stats.append(dict(model=variant,n=len(te),best_epoch=epoch,val_mae=history[epoch-1],**metrics(test.actual,pred)))
        curves.extend(dict(model=variant,epoch=j+1,val_mae=v) for j,v in enumerate(history))
        torch.save(dict(variant=variant,dims=dims,state=model.state_dict()),folder/f"{variant}.pt")
        print(folder.name,variant,round(stats[-1]["mae"],3),flush=True)
    test.to_json(folder/"predictions.jsonl",orient="records",lines=True,force_ascii=False,double_precision=15)
    pd.DataFrame(stats).to_csv(folder/"metrics.csv",index=False)
    pd.DataFrame(curves).to_csv(folder/"validation.csv",index=False)
    pd.DataFrame(shuffles).to_csv(folder/"shuffle.csv",index=False)
    gain = (test.M1-test.actual).abs()-(test.M5-test.actual).abs()
    low,high = interval(gain.to_numpy())
    (folder/"comparison.json").write_text(json.dumps(dict(
        threshold=threshold, split=split,seed=seed,n_train=len(tr),n_validation=len(va),n_test=len(te),
        gain=float(gain.mean()),ci_low=low,ci_high=high,n_bootstrap=2000,
        train_target_mean=baseline,test_target_mean=float(test.actual.mean())),indent=2))
    genres = []
    for name,subset in test.explode("genres").dropna(subset=["genres"]).groupby("genres"):
        m1 = metrics(subset.actual,subset.M1)
        m5 = metrics(subset.actual,subset.M5)
        genres.append(dict(genre=name,n=len(subset),m1_mae=m1["mae"],m5_mae=m5["mae"],gain=m1["mae"]-m5["mae"]))
    pd.DataFrame(genres).sort_values("n",ascending=False).to_csv(folder/"genres.csv",index=False)


def run_all(root, out):
    run(root,out,1000,"split",list(VARIANTS),SEED)
    for threshold,split in [(300,"split"),(1000,"developer_split")]:
        run(root,out,threshold,split,["M1","M2","M5"],SEED)
    for seed in [17,73]:
        run(root,out,1000,"split",["M1","M5"],seed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    run_all(args.data,args.out)

