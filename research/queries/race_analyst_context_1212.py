"""Context of one Wolverhampton card's runners, 12 December 2026 (read-only).

For the runners of eight races: runs before the day, and first time for the yard, with the jockey, as a gelding or in
an item of headgear. No finishing place and no comment is read. Same rules as race_analyst_comments.py.
"""
import json, re, sqlite3
import pandas as pd

CARDS = json.loads(r'''{"1637349":{"d":"2026-12-12","r":{"1":"Miss Deeds","2":"Dubai Jimmy","3":"Goldtrader","4":"Namrood","5":"Pull And Prey","6":"Romantic Pursuit","7":"Spirit Of Glory"}},"1637350":{"d":"2026-12-12","r":{"1":"Naples","2":"Pulsar Star","3":"Mc'Ted","4":"Oxford Circus","5":"Nibras Rainbow","6":"Squiffy","7":"Coilltedudeisback","8":"All About George"}},"1637351":{"d":"2026-12-12","r":{"1":"Made All","2":"Urban Road","4":"Under The Sun","5":"Blue Hill","6":"Port Noir","7":"Magic Runner","8":"Outrace"}},"1637352":{"d":"2026-12-12","r":{"2":"Zryan","3":"Watch The King","4":"The Sweet Escape","5":"Colonnade","6":"Merci Monsieur","7":"Morcar"}},"1637353":{"d":"2026-12-12","r":{"1":"Magic Metallurgy","3":"Tutts Clump","4":"Velvet Vega"}},"1637354":{"d":"2026-12-12","r":{"1":"Intervention","2":"Edmond Halley","3":"Bad Habits","4":"Kit Gabriel","5":"Beauzon","6":"Wish This","7":"Cooramook","8":"Tactical Plan","9":"Bomb Squad","10":"Lady Delila"}},"1637355":{"d":"2026-12-12","r":{"1":"Bajan Bandit","2":"Yehudi","3":"Ziggy's Condor","4":"San Juanito","5":"El Fox","6":"Prince Ali","7":"Tortola"}},"1637356":{"d":"2026-12-12","r":{"1":"Aerial Silk","2":"Anton Mauve","3":"Ubetterseethis","4":"Palliser","5":"Zipwire","6":"Amber Hamur","7":"Credit Forgedd It","8":"Q T Pie","9":"Akrivos"}}}''')

def context(conn):
    norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", str(s).lower())); yard = lambda s: str(s or "").strip().lower()
    names = {norm(h) for v in CARDS.values() for h in v["r"].values()}
    allh = [r[0] for r in conn.execute("SELECT DISTINCT horse_name FROM race_results")]; mine = [h for h in allh if norm(h) in names]
    q = ",".join("?" * len(mine)); cols = "race_date, race_time, track, horse_name, horse_age, horse_sex, headgear, trainer, jockey_name, career_runs, days_since_lr, stallion"
    h = pd.read_sql_query(f"SELECT {cols} FROM race_results WHERE horse_name IN ({q}) AND race_date <= '2026-12-12' ORDER BY race_date, race_time", conn, params=mine); h["k"] = h.horse_name.map(norm)
    print(f"\n== 4. context: {len(names)} runners, {h.k.nunique()} found, {len(h):,} rows; last date read {h.race_date.max()}")
    for race, v in CARDS.items():
        for cloth, name in v["r"].items():
            a = h[h.k == norm(name)]; day = a[a.race_date == v["d"]]
            if len(day): a = a[a.horse_name == day.horse_name.iloc[-1]]        # the exact spelling keeps an older namesake out
            p = a[a.race_date < v["d"]]; o = dict(race=race, cloth=cloth, spellings=sorted(set(a.horse_name)), sires=sorted({str(x) for x in a.stallion.dropna()}), runs_held=len(p))
            if len(day): x = day.iloc[-1]; o["today"] = dict(sex=x.horse_sex, gear=x.headgear, trainer=x.trainer, jockey=x.jockey_name, runs_before=None if pd.isna(x.career_runs) else int(x.career_runs), days=None if pd.isna(x.days_since_lr) else int(x.days_since_lr), age=x.horse_age)
            if len(p):
                l = p.iloc[-1]; o["last"] = dict(date=l.race_date, sex=l.horse_sex, gear=l.headgear, trainer=l.trainer, career_runs=None if pd.isna(l.career_runs) else int(l.career_runs))
                o["gear_worn"] = sorted({i for g in p.headgear.dropna() for i in str(g).split()}); o["sexes"] = list(dict.fromkeys(str(s) for s in p.horse_sex.dropna())); o["yards"] = list(dict.fromkeys(str(s) for s in p.trainer.dropna()))
                o["jockeys"] = p.jockey_name.dropna().value_counts().to_dict()
            print("CTX " + json.dumps(o, default=str))

if __name__ == "__main__":
    import sys
    context(sqlite3.connect(f"file:{sys.argv[1] if len(sys.argv) > 1 else 'horse_racing.db'}?mode=ro", uri=True))
