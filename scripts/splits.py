"""Create deterministic partitions with artwork groups, and with developer groups."""
import argparse
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 4908
NAMES = np.array(["train", "validation", "test"])


class Groups:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def devkeys(names):
    return sorted(set(str(n).strip().casefold() for n in names if str(n).strip()))


def assign(groups, frame):
    """Greedily balance cohort, rating, and genre strata at approximate 70/15/15 ratios."""
    def stratum(row):
        genres = [g for g in row.genres if g not in ("Indie", "Early Access")]
        tag = genres[0] if genres else "Other"
        rating_bin = int(np.searchsorted([60, 70, 80, 90], row.actual, side="right"))
        return (int(row.reviews >= 1000), rating_bin, tag)
    strata = [stratum(r) for r in frame.itertuples()]
    counts = Counter(strata)
    strata = [s if counts[s] >= 20 else (s[0], s[1], "Other/sparse") for s in strata]
    strata_ids = {k: j for j, k in enumerate(sorted(set(strata)))}
    codes = np.array([strata_ids[s] for s in strata])
    members = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    rng = np.random.default_rng(SEED)
    order = list(members)
    rng.shuffle(order)
    order.sort(key=lambda k: -len(members[k]))
    proportions = np.array([.70, .15, .15])
    targets = proportions[:, None] * np.bincount(codes)[None, :]
    current = np.zeros_like(targets)
    totals = np.zeros(3)
    ntarget = proportions * len(frame)
    out = np.empty(len(frame), dtype=int)
    for group in order:
        idx = members[group]
        inv = np.bincount(codes[idx], minlength=targets.shape[1])
        # Change in weighted squared allocation error.
        delta = ((2 * (current-targets) * inv + inv**2) / targets).sum(axis=1)
        delta += (2 * (totals-ntarget)*len(idx) + len(idx)**2) / ntarget
        split = int(np.argmin(delta))
        current[split] += inv
        totals[split] += len(idx)
        out[idx] = split
    return NAMES[out]


def make_splits(root):
    frame = pd.read_json(root / "candidates.jsonl", lines=True).sort_values("app_id")
    with np.load(root / "embeddings.npz") as pack:
        hashes = pd.DataFrame({"app_id":pack["app_id"], "phash":pack["phash"]})
    audit = pd.read_csv(root / "image_audit.csv")
    valid_ids = set(audit.loc[audit.ok, "app_id"])
    assert valid_ids == set(hashes.app_id)
    frame = frame.merge(hashes, validate="one_to_one").sort_values("app_id").reset_index(drop=True)
    # Steam also lists utilities and production software. Preserve missing genre rows.
    software = {"utilities", "design & illustration", "animation & modeling", "video production",
                "game development", "web publishing", "education", "audio production",
                "software training", "photo editing", "movie", "accounting"}
    gameplay = {"action","adventure","casual","simulation","rpg","strategy","sports","racing","massively multiplayer"}
    def software_only(tags):
        tags = {t.casefold() for t in tags}
        return bool(tags & software) and not bool(tags & gameplay)
    removed = frame.genres.map(software_only)
    frame.loc[removed, ["app_id","name","reviews","genres"]].to_json(root/"excluded_software.jsonl",orient="records",lines=True,force_ascii=False)
    frame = frame.loc[~removed].reset_index(drop=True)
    groups = Groups(len(frame))
    # For <=4 differing bits at least one of five disjoint slices must be identical.
    masks = [(0, 13), (13, 13), (26, 13), (39, 13), (52, 12)]
    buckets = defaultdict(list)
    hvals = [int(x, 16) for x in frame.phash]
    pairs = []
    for i, h in enumerate(hvals):
        keys = [(lo, (h >> lo) & ((1 << width)-1)) for lo, width in masks]
        others = {j for k in keys for j in buckets[k]}
        for j in sorted(others):
            distance = (h ^ hvals[j]).bit_count()
            if distance <= 4:
                groups.join(i, j)
                pairs.append((int(frame.app_id.iat[i]),int(frame.app_id.iat[j]),distance))
        for k in keys:
            buckets[k].append(i)
    art = np.array([groups.root(i) for i in range(len(frame))])
    frame["art_group"] = frame.app_id.to_numpy()[art]
    titles = {}
    for i, title in enumerate(frame.name.fillna("")):
        key = " ".join(unicodedata.normalize("NFKC",str(title).replace("®","").replace("™","")).casefold().split())
        if key:
            groups.join(i, titles.setdefault(key,i))
    title_art = np.array([groups.root(i) for i in range(len(frame))])
    frame["title_art_group"] = frame.app_id.to_numpy()[title_art]
    frame["split"] = assign(title_art, frame)
    first = {}
    for i, names in enumerate(frame.developers):
        for d in devkeys(names):
            groups.join(i, first.setdefault(d, i))
    developer = np.array([groups.root(i) for i in range(len(frame))])
    frame["developer_group"] = frame.app_id.to_numpy()[developer]
    frame["developer_split"] = assign(developer, frame)
    for key, split in [("art_group","split"),("developer_group","developer_split"),("art_group","developer_split")]:
        assert frame.groupby(key)[split].nunique().max() == 1
    known = {}
    for i, row in frame.iterrows():
        for name in devkeys(row.developers):
            assert known.setdefault(name, row.developer_split) == row.developer_split
    frame.to_json(root / "games.jsonl", orient="records", lines=True, force_ascii=False, double_precision=15)
    pd.DataFrame(pairs, columns=["app_id_a","app_id_b","hamming_distance"]).to_csv(root / "near_duplicates.csv",index=False)
    print(frame.groupby(["split",frame.reviews>=1000]).size().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    make_splits(p.parse_args().data)

