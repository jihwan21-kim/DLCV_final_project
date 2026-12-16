"""Reload every saved head and verify IDs, partition isolation, and reported metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from splits import devkeys
from train import Regressor, interval, metrics, transform


def verify(root,results):
    games=pd.read_json(root/"games.jsonl",lines=True)
    assert games.app_id.is_unique
    assert np.allclose(games.actual,100*games.positive/(games.positive+games.negative))
    assert (games.reviews == games.positive+games.negative).all()
    for name in ["split","developer_split"]:
        assert games.groupby("title_art_group")[name].nunique().max()==1
    devsets={s:{d for ds in sub.developers for d in devkeys(ds)} for s,sub in games.groupby("developer_split")}
    assert not (devsets["train"] & devsets["test"] or devsets["train"] & devsets["validation"] or devsets["test"] & devsets["validation"])
    with np.load(root/"embeddings.npz") as enc:
        lookup=pd.Index(enc["app_id"])
        raw=enc["features"]
        assert lookup.is_unique and raw.shape==(len(lookup),512)
        assert np.isfinite(raw).all()
        done=0
        for folder in sorted(results.glob("*_s*")):
            info=json.loads((folder/"comparison.json").read_text())
            test=games[(games[info["split"]]=="test") & (games.reviews>=info["threshold"])].sort_values("app_id")
            pred=pd.read_json(folder/"predictions.jsonl",lines=True)
            assert np.array_equal(test.app_id,pred.app_id)
            assert np.allclose(test.actual,pred.actual)
            conf=json.loads((folder/"preprocessing.json").read_text())
            found=lookup.get_indexer(test.app_id)
            assert np.all(found>=0)
            x=transform(test,raw[found],conf)
            idx=torch.arange(len(test))
            for saved in pd.read_csv(folder/"metrics.csv").itertuples():
                k=saved.model
                vec=pred[k].to_numpy()
                assert np.all(np.isfinite(vec)) and np.all((vec>=0)&(vec<=100))
                if k=="B0":
                    assert np.allclose(vec,info["train_target_mean"])
                else:
                    ck=torch.load(folder/f"{k}.pt",weights_only=True,map_location="cpu")
                    model=Regressor(ck["variant"],ck["dims"])
                    model.load_state_dict(ck["state"]);model.eval()
                    with torch.no_grad():
                        assert np.allclose(model(x,idx).numpy(),vec,atol=2e-5)
                v=metrics(pred.actual,vec)
                assert abs(saved.mae-v["mae"])<1e-6 and abs(saved.rmse-v["rmse"])<1e-6
                done+=1
            gain=(pred.M1-pred.actual).abs()-(pred.M5-pred.actual).abs()
            assert abs(info["gain"]-gain.mean())<1e-6
            assert np.allclose(interval(gain.to_numpy()),[info["ci_low"],info["ci_high"]])
    print(f"Verified {done} model results across all five runs, including reloads and split isolation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--results",type=Path,default=Path("results"))
    args=p.parse_args();verify(args.data,args.results)

