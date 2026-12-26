"""The retrained price served (the owner, 26 Dec 2026: "fix all the findings and implement recommendations"; ledger serve-retrained-0116).

    python -m pipeline.retrained               wait to the cut-off for the day's two files, then give predictions/<day>.csv the retrained price
    python -m pipeline.retrained --rehearse    the same with nothing written; every morning before the start date is a rehearsal by itself

From the race day named in data/models/retrained_price.json, predicted_bfsp in s3 predictions/<day>.csv, the one file the live trader, the lay book, the hourly
e-mail, the results' scoring and the replays read, is the retrained price: price_layer of s3 shadow/candidate_v2/<day>.csv (research/shadow/candidate.py, frozen).
serve-retrained.yml runs this once both files are there.

- One price a day. Nothing is changed after the cut-off (05:10 London: the lay book reads the file at 05:14, the trader from 05:15), or once the trader has
  started the day. A retrained price that comes late leaves the day on the price before it.
- A race whole or not at all: it is swapped when every runner the file has in it has a retrained price over 1; else it keeps its price.
- Done as the miss memory does it (model/miss_memory.py): the race's book stays what it was, so on the all-weather it stays at the level the correction set, as the
  forward test puts it (candidate-forward-1225); the chance is one over the new price, made to sum to one. The memory and the all-weather member are not put on it.
- predicted_bfsp_before_retrained keeps the price before it on every runner; its presence says the day has been done, so a second pass changes nothing. What stood in
  predicted_bfsp_pre_memory, _pre_aw and the rest stays: the memory goes on learning from the price it is defined on (miss_memory.PRICE_COLS). The file as it was is
  kept at predictions_original/<day>.csv.
- The day as a whole stays on the price before it when the checks of the switch file fail: the model's sha256, a race's chances that do not sum to one, the share of
  races swapped, the correlation with today's price, the mean move. Any failure leaves the file as it was: the swap is one write, on condition that nobody has
  written the file since it was read.
- A second run of the predictions (predict.yml by hand) goes through at_write: on a day already done it writes the day's prices again, not the older ones.

What is printed is public: counts and the checks' own numbers, no runner and no price.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.miss_memory import _track_key, horse_key  # noqa: E402

log = logging.getLogger("pipeline.retrained")
SWITCH = ROOT / "data/models/retrained_price.json"
SERVED, KEEP, SHADOW = "predictions", "predictions_original", "shadow/candidate_v2"
PRICE, CHANCE, KEPT = "predicted_bfsp", "predicted_win_prob", "predicted_bfsp_before_retrained"
LONDON, MISSING, TAKEN = ZoneInfo("Europe/London"), {"404", "NoSuchKey", "NotFound"}, (409, 412)


class Waiting(Exception):
    """A file of the day is still to come."""


class NotServed(Exception):
    """The day stays on the price it has; the message says why (public: counts only)."""


def setting(path=SWITCH) -> dict | None:
    """The switch file; None, and so the price as it was, when it is off or cannot be read."""
    try:
        s = json.loads(Path(path).read_text())
        date.fromisoformat(s["from"])
        datetime.strptime(s["cut_off_london"], "%H:%M")
        s = {**s, **{k: float(s[k]) for k in ("min_share_of_races", "min_correlation", "max_mean_move")}, "model_sha256": str(s["model_sha256"])}
        return s if s["on"] is True else None
    except Exception as e:  # noqa: BLE001 - never a reason not to serve
        log.warning(f"{path} not read ({type(e).__name__}): the retrained price is off")
        return None


def cut_off(day, s) -> datetime:
    return datetime.strptime(f"{day} {s['cut_off_london']}", "%Y-%m-%d %H:%M").replace(tzinfo=LONDON).astimezone(timezone.utc)


# ---------------------------------------------------------------------------------------------------------------- S3
class Store:
    def __init__(self, client=None):
        if client is None:
            import boto3
            client = boto3.client("s3")
        self.s3, self.bucket = client, os.environ.get("ULTRA_BETTING_S3_BUCKET") or "ashcroft"

    def _get(self, call, key, tries=3):
        for left in range(tries - 1, -1, -1):
            try:
                return call(Bucket=self.bucket, Key=key)
            except Exception as e:  # noqa: BLE001
                if str(((getattr(e, "response", None) or {}).get("Error") or {}).get("Code")) in MISSING:
                    return None
                if not left:
                    raise
                time.sleep(2)

    def read(self, key):
        """(bytes, ETag), or None where S3 says there is no such object; any other answer is tried again, then raised."""
        o = self._get(self.s3.get_object, key)
        return None if o is None else (o["Body"].read(), o["ETag"])

    def there(self, key) -> bool:
        return self._get(self.s3.head_object, key) is not None

    def any(self, prefix) -> bool:
        return bool(self._get(lambda Bucket, Key: self.s3.list_objects_v2(Bucket=Bucket, Prefix=Key, MaxKeys=1), prefix).get("KeyCount"))

    def put(self, key, body: bytes, **when) -> bool:
        """False when the condition no longer holds (somebody wrote the object since it was read)."""
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, **when)
            return True
        except Exception as e:  # noqa: BLE001
            if when and ((getattr(e, "response", None) or {}).get("ResponseMetadata") or {}).get("HTTPStatusCode") in TAKEN:
                return False
            raise


# ------------------------------------------------------------------------------------------------------- the prices
def _table(raw: bytes) -> pd.DataFrame:
    """A CSV as text, so what is not changed is written back letter for letter."""
    return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)


def _race(track, off) -> pd.Series:
    """The course's letters and the time off as the card writes it: 1.05, 1:05 and 01:05 are one."""
    def hhmm(v):
        m = re.fullmatch(r"(\d{1,2})[.:](\d{2})(?:[.:]\d{2})?", str(v).strip())
        return f"{int(m[1])}:{m[2]}" if m else str(v).strip()
    return track.map(_track_key) + "|" + off.map(hhmm)


def retrained(raw: bytes, said: bytes, day, s) -> pd.DataFrame:
    """The day's retrained price (race, horse, price), checked against its companion and itself."""
    d, x = json.loads(said), _table(raw)
    if d.get("model_sha256") != s["model_sha256"]:
        raise NotServed("the retrained price was made with another model than the one named in data/models/retrained_price.json")
    if d.get("day") != str(day) or d.get("late") or set(x["race_date"]) != {str(day)} or d.get("runners") != len(x):
        raise NotServed("the retrained price's file and its companion are not the day's own")
    q = pd.DataFrame({"race": _race(x["track"], x["race_time"]), "horse": x["horse_name"].map(horse_key), "price": pd.to_numeric(x["price_layer"], errors="coerce")})
    q = q[(np.isfinite(q["price"]) & (q["price"] >= 1)).groupby(q["race"]).transform("all")]          # a race with a runner unpriced keeps the price it has
    if bad := int((~((1 / q["price"]).groupby(q["race"]).sum().sub(1).abs() <= 0.005)).sum()):
        raise NotServed(f"in {bad} of {q['race'].nunique()} races the retrained chances do not sum to one")
    return q


def swap(p: pd.DataFrame, q: pd.DataFrame) -> tuple:
    """(p's prices with q's in the races q covers whole, each race's book as it was; which rows were swapped; the race of each row)."""
    race, horse, old = _race(p["venue"].astype(str), p["race_time"].astype(str)), p["runner_name"].map(horse_key), pd.to_numeric(p[PRICE], errors="coerce")
    at = q.drop_duplicates(["race", "horse"], keep=False).set_index(["race", "horse"])["price"]
    new = pd.Series(at.reindex(pd.MultiIndex.from_arrays([race, horse])).to_numpy(float), index=p.index)
    ok = np.isfinite(new) & (new > 1) & np.isfinite(old) & (old > 1) & horse.ne("") & ~pd.DataFrame({"r": race, "h": horse}).duplicated(keep=False)
    done = ok.groupby(race).transform("all")
    new = np.maximum(new * (1 / new).groupby(race).transform("sum") / (1 / old).groupby(race).transform("sum"), 1.01)
    return new.where(done, old), done, race


def chances(price, race) -> pd.Series:
    """As the miss memory makes them: one over the price, the race's sum one."""
    return (1 / price) / (1 / price).groupby(race).transform("sum")


def checked(old, new, done, race, s) -> dict:
    """The day's counts, or NotServed: too few races, or prices too far from today's to be the same card's."""
    many = race.groupby(race).transform("size") > 1
    n, k = race[many].nunique(), race[done].nunique()
    said = {"runners": len(race), "races": int(n), "races_retrained": int(k), "runners_retrained": int(done.sum())}
    if not n or k / n < s["min_share_of_races"]:
        raise NotServed(f"{k} of {n} races could be given the retrained price, under {s['min_share_of_races']:.0%}")
    a, b = (np.log(v[done]) - np.log(v[done]).groupby(race[done]).transform("mean") for v in (old, new))
    said |= {"correlation": round(float(np.corrcoef(a, b)[0, 1]), 4), "mean_move": round(float((a - b).abs().mean()), 4)}
    if not said["correlation"] >= s["min_correlation"]:
        raise NotServed(f"the retrained price correlates {said['correlation']} with today's within races, under {s['min_correlation']}")
    if not said["mean_move"] <= s["max_mean_move"]:
        raise NotServed(f"the retrained price is {said['mean_move']} from today's on average (in logs), over {s['max_mean_move']}")
    return said


def rewritten(raw: bytes, q: pd.DataFrame, s) -> tuple:
    """(the predictions file with the retrained price in it, the day's counts); read back as the trader reads it before anyone else can."""
    t = _table(raw)
    old = pd.to_numeric(t[PRICE], errors="coerce")
    new, done, race = swap(t, q)
    said, out = checked(old, new, done, race, s), t.copy()
    out[KEPT] = t[PRICE]
    for col, v in ((PRICE, new), (CHANCE, chances(new.where(done), race))):
        out.loc[done, col] = [repr(float(x)) for x in v[done]]
    body = out.to_csv(index=False).encode()
    back, mine = pd.read_csv(io.BytesIO(body), dtype={"race_time": str, "market_id": str}), [PRICE, CHANCE, KEPT]
    if not (_table(body).drop(columns=mine).equals(t.drop(columns=mine[:2])) and np.allclose(back[PRICE], new, rtol=1e-12, equal_nan=True)
            and np.allclose(back[KEPT], old, rtol=1e-12, equal_nan=True)):
        raise NotServed("the file did not read back as it was written")
    return body, said


def started(day, store) -> bool:
    """The live trader has started the day, so its price is taken: it reads the predictions once, at its start, and writes trading/private/live/<day>/funds_trade_*.json
    just before (auto_trade.keep_funds). It asks for no book before 05:15, so a session started early by hand is seen by that file, not by a book or a bet."""
    return store.any(f"trading/private/live/{day}/funds_trade_") or store.any(f"trading/live/{day}/") or store.there(f"betfair_live/{day}/books_trader.csv.gz")


def once(day, store, s, now, rehearse=False) -> dict:
    """One look: {'state': 'already'}, or the counts of a swap made (or rehearsed). Waiting, NotServed or S3's own error else, and the file as it was."""
    if (got := store.read(f"{SERVED}/{day}.csv")) is None:
        raise Waiting("the predictions are not there")
    if KEPT in _table(got[0]).columns:
        return {"state": "already"}
    raw, said = (store.read(f"{SHADOW}/{day}.{x}") for x in ("csv", "json"))
    if raw is None or said is None:
        raise Waiting("the retrained price is not there")
    body, told = rewritten(got[0], retrained(raw[0], said[0], day, s), s)
    if rehearse:
        return {"state": "rehearsed", **told}
    if started(day, store):
        raise NotServed("the live trader has started the day on the price before it")
    store.put(f"{KEEP}/{day}.csv", got[0])
    if now() >= cut_off(day, s):
        raise NotServed(f"it was {s['cut_off_london']} London before the file could be written")
    if not store.put(f"{SERVED}/{day}.csv", body, IfMatch=got[1]):
        raise Waiting("the predictions were written again in the meantime")
    return {"state": "now", **told}


def at_write(df: pd.DataFrame, day, prefix=SERVED, store=None, switch=SWITCH) -> pd.DataFrame:
    """The frame pipeline/predict.py is about to write. On a day whose file already carries the retrained price, the day's prices put into the new frame, each race
    whole or not at all, so that a second run cannot take them out under the trader; else, and on any failure, df itself."""
    try:
        s = setting(switch)
        if prefix != SERVED or s is None or str(day) < s["from"] or (got := (store or Store()).read(f"{SERVED}/{day}.csv")) is None:
            return df
        was = _table(got[0])
        if KEPT not in was.columns:
            return df
        race = _race(was["venue"], was["race_time"])
        done = was[PRICE].ne(was[KEPT]).groupby(race).transform("any")
        q = pd.DataFrame({"race": race, "horse": was["runner_name"].map(horse_key), "price": pd.to_numeric(was[PRICE], errors="coerce")})[done]
        new, on, race = swap(df, q)
        out = df.copy()
        out[KEPT] = out[PRICE]
        out[PRICE] = new.where(on, out[PRICE])
        out[CHANCE] = chances(new.where(on), race).where(on, out[CHANCE])
        log.info(f"{day}: written again with the day's retrained price: {race[on].nunique()} of the {q['race'].nunique()} races that had it, {int(on.sum())} runners")
        return out
    except Exception as e:  # noqa: BLE001 - never a reason not to write the day's predictions
        print(f"::warning::{day}: whether the day had the retrained price is not known ({type(e).__name__}): written with the price before it", flush=True)
        return df


# ---------------------------------------------------------------------------------------------------------- the job
def serve(day, s, store, now=lambda: datetime.now(timezone.utc), sleep=time.sleep, rehearse=False) -> dict:
    """Looks once a minute until it is done or the cut-off has come. {'state': now | already | rehearsed | no, ...}; 'why' with no."""
    why = said = f"it was past {s['cut_off_london']} London"
    first = True
    while (rehearse and first) or now() < cut_off(day, s):
        first = False
        try:
            return once(day, store, s, now, rehearse)
        except (Waiting, NotServed) as e:
            why = str(e)
        except Exception as e:  # noqa: BLE001 - the file is as it was; looked at again
            why = f"it could not be read or written ({type(e).__name__})"
        if why != said:
            log.info(f"{day}: {why}; looked at again each minute to {s['cut_off_london']} London")
            said = why
        sleep(60)
    try:                                     # a schedule that comes late: another machine may have done the day in time
        if (got := store.read(f"{SERVED}/{day}.csv")) and KEPT in _table(got[0]).columns:
            return {"state": "already"}
    except Exception as e:  # noqa: BLE001
        why = f"{why}; and the file could not be read again ({type(e).__name__})"
    return {"state": "no", "why": why}


def main(argv=None, store=None, now=lambda: datetime.now(timezone.utc), sleep=time.sleep, switch=SWITCH) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", default="", help="YYYY-MM-DD; today in London without it")
    ap.add_argument("--rehearse", action="store_true", help="look and count, write nothing")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    day, s = str(date.fromisoformat(a.day) if a.day else now().astimezone(LONDON).date()), setting(switch)
    if s is None:
        log.info("the retrained price is off (data/models/retrained_price.json)")
        return 0
    rehearse = a.rehearse or day < s["from"]
    got = serve(day, s, store or Store(), now, sleep, rehearse)
    log.info(f"{day}{' (rehearsal, nothing written)' if rehearse else ''}: {json.dumps(got)}")
    if got["state"] == "no" and not rehearse:
        print(f"::warning::{day}: served at the price before the retrained one: {got['why']}", flush=True)
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            f.write(f"state={got['state']}\ntell={'' if rehearse else got.get('why', '')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
