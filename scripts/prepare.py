"""Download a pinned metadata snapshot and its real Steam headers; audit every row."""
import argparse
import asyncio
import hashlib
import io
import json
import time
from pathlib import Path

import aiohttp
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

REV = "3466fde01ee75553ad9cfa3f67a84f3969ae7694"
SHA = "775b17f2a5a52b96a8441739cd0dd4939916335b6edeebbfc4a1b238388c5a77"
SOURCE = f"https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/{REV}/data/train-00000-of-00001.parquet"
COLUMNS = ["appID", "name", "release_date", "positive", "negative", "price", "developers", "genres", "header_image"]
AS_OF = "2026-12-07"


def catalog(root):
    import urllib.request
    root.mkdir(parents=True, exist_ok=True)
    path = root / "steam.parquet"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE, tmp)
        tmp.replace(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA:
            raise ValueError("Metadata checksum mismatch")
    raw = pq.read_table(path, columns=COLUMNS).to_pandas()
    rows = raw.drop_duplicates("appID").rename(columns={"appID": "app_id"}).copy()
    for col in ("positive", "negative", "price"):
        rows[col] = pd.to_numeric(rows[col], errors="coerce")
    total = rows.positive + rows.negative
    released = pd.to_datetime(rows.release_date, format="mixed", errors="coerce") <= pd.Timestamp(AS_OF)
    valid = rows.app_id.str.fullmatch(r"\d+").fillna(False) & released & (rows.positive >= 0) & (rows.negative >= 0)
    rows["reviews"] = total
    rows = rows.loc[valid & (total >= 300)].copy()
    rows["actual"] = 100.0 * rows.positive / rows.reviews
    def labels(cell):
        return sorted(set(str(x).strip() for x in ([] if cell is None else cell) if str(x).strip()))
    for col in ("developers", "genres"):
        rows[col] = rows[col].map(labels)
    rows["price"] = rows.price.where(rows.price >= 0)
    rows["app_id"] = rows.app_id.astype(int)
    rows.sort_values("app_id", inplace=True)
    rows.to_json(root / "candidates.jsonl", orient="records", lines=True, force_ascii=False, double_precision=15)
    audit = dict(source=SOURCE, revision=REV, parquet_sha256=SHA, as_of=AS_OF, rows=len(raw),
                 duplicate_app_ids=int(raw.appID.duplicated().sum()), valid_rows=int(valid.sum()),
                 candidates_300=len(rows), candidates_1000=int((rows.reviews >= 1000).sum()))
    (root / "catalog_audit.json").write_text(json.dumps(audit, indent=2))
    return rows


async def headers(root, rows, workers=12, rate=12.):
    images = root / "images"
    images.mkdir(exist_ok=True)
    queue = asyncio.Queue()
    for row in rows.itertuples(index=False):
        queue.put_nowait((row.app_id, row.header_image))
    audit = []
    started = time.monotonic()
    gate = asyncio.Lock()
    next_request = 0.0
    async def pace():
        nonlocal next_request
        async with gate:
            now = time.monotonic()
            await asyncio.sleep(max(0., next_request-now))
            next_request = time.monotonic() + 1/rate
    timeout = aiohttp.ClientTimeout(total=22, connect=8)
    async with aiohttp.ClientSession(trust_env=True, timeout=timeout, connector=aiohttp.TCPConnector(limit=workers)) as session:
        async def worker():
            while not queue.empty():
                app_id, url = queue.get_nowait()
                path = images / f"{app_id}.jpg"
                error = ""
                if not isinstance(url,str) or not url.startswith("https://"):
                    audit.append(dict(app_id=app_id, ok=False, sha256="", width=0, height=0, error="Missing header URL"))
                    continue
                for attempt in range(5):
                    try:
                        if path.exists():
                            data = path.read_bytes()
                        else:
                            await pace()
                            async with session.get(url) as response:
                                response.raise_for_status()
                                data = await response.read()
                        with Image.open(io.BytesIO(data)) as im:
                            im.load()
                            w, h = im.size
                            if min(w, h) < 32:
                                raise ValueError("tiny image")
                        if not path.exists():
                            tmp = path.with_suffix(".part")
                            tmp.write_bytes(data)
                            tmp.replace(path)
                        audit.append(dict(app_id=app_id, ok=True, sha256=hashlib.sha256(data).hexdigest(),
                                          width=w, height=h, error=""))
                        break
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {str(exc)[:160]}"
                        if path.exists():
                            path.unlink()
                        if isinstance(exc, aiohttp.ClientResponseError) and exc.status in (400, 401, 403, 404, 410):
                            break
                        if attempt < 4:
                            delay = 0.8 * 2 ** attempt
                            if isinstance(exc, aiohttp.ClientResponseError) and exc.status == 429:
                                wait = (exc.headers or {}).get("Retry-After","")
                                delay = max(delay, float(wait) if wait.isdigit() else 2.)
                            await asyncio.sleep(delay)
                if not path.exists():
                    audit.append(dict(app_id=app_id, ok=False, sha256="", width=0, height=0, error=error))
                if len(audit) % 250 == 0:
                    print(f"Headers {len(audit)}/{len(rows)}, valid {sum(x['ok'] for x in audit)}, {time.monotonic()-started:.0f}s", flush=True)
        await asyncio.gather(*(worker() for _ in range(workers)))
    pd.DataFrame(audit).sort_values("app_id").to_csv(root / "image_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    eligible = catalog(args.data)
    asyncio.run(headers(args.data, eligible, args.workers))

