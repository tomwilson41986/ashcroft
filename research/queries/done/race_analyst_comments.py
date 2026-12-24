"""What race comments describe, and the context of ten Wolverhampton cards' runners (read-only).

1. Coverage of race_results.comment by code and year.
2. Phrases of one to four words by how many comments hold them (300 or more), with the mean place in the comment
   (0 start, 1 end). Counts only: no comment is printed.
3. How many comments each event tag of the race analyst covers, the median furlongs out it is said at, and the
   commonest clauses (four words or fewer, 300 or more comments) that no tag covers.
4. For the runners of ten races (15 and 22 December 2026): runs before the day, and first time for the yard, with the
   jockey, as a gelding or in an item of headgear. Finishing places and comments of those days are not read.

21 December 2026 is left out everywhere, and 22 December is left out of 1 to 3: they are kept for tests.
"""
import collections, json, re, sqlite3, time
import pandas as pd

t0 = time.time(); MIN = 300
CARDS = json.loads(r'''{"1637907":{"d":"2026-12-15","r":{"1":["Sapphire Steps","T Eaves"],"2":["Abduction","Jason Watson"],"3":["Foothold","Paddy Bradley"],"4":["Slack Bob","Marco Ghiani"],"5":["Reader","Shay Farmer (5)"],"6":["Get An Attitude","C Lee"],"7":["Mighty Vega","K T O'Neill"],"8":["Ribble Emperor","Billy Loughnane"],"9":["Banner Beauty","William Carson"],"10":["Good Karma","Ethan Tindall (5)"]}},"1639441":{"d":"2026-12-22","r":{"1":["Fridaysman","Cam Hardie"],"2":["Last Man Standing","Aiden Brookes"],"3":["Micro Flame","L Morris"],"4":["Mohave Desert","Elle-May Croot (5)"],"5":["Mt Rushmore","George Wood"],"6":["Sergei Breeze","Charlie Tucker (7)"],"7":["Why Not Win","Oliver Stammers"],"9":["Zaffiro","Billy Loughnane"],"10":["Provencal","Cieren Fallon"]}},"1639442":{"d":"2026-12-22","r":{"1":["Brasil Power","Billy Loughnane"],"2":["Way Of Life","Olivia Tubb"],"3":["Rajapour","Mark Winn"],"4":["Liam Mera Kai","Edward Greatrex"],"5":["Duc De Kent","Ryan Kavanagh"],"6":["The Resdev Tyke","Joanna Mason"],"7":["Barachiel","L Morris"],"8":["Charlie's Choice","Jack Dace"],"9":["The Dark Baron","K T O'Neill"]}},"1639443":{"d":"2026-12-22","r":{"1":["Samra Green","Pierre-Louis Jamin"],"2":["Al Durry","Callum Rodriguez"],"3":["Sibling Rivelry","Jack Dace"],"4":["Melody De Vega","Billy Loughnane"],"5":["Lunella","Joanna Mason"]}},"1639444":{"d":"2026-12-22","r":{"1":["Noelies Dream","Edward Greatrex"],"2":["Far Too Fizzy","Laura Pearson"],"3":["Macarone","K T O'Neill"],"4":["Monsieur Patat","D Egan"],"5":["Fuseboard","Joey Haynes"],"6":["Guernsey Angel","T Eaves"],"7":["Macanudo","Billy Loughnane"],"8":["King Of Charm","L Morris"]}},"1639445":{"d":"2026-12-22","r":{"1":["Nzuri","K T O'Neill"],"2":["Present Times","Callum Rodriguez"],"3":["Evocative Spark","Ethan Tindall"],"4":["Night Mission","Alistair Rawlinson"],"5":["Dark Mandate","Callum Hutchinson"],"6":["Hk Fourteen","Darragh O'Sullivan"],"7":["Surgeon Commander","Finley Marsh"],"8":["Red Walls","Isobelle Chalmers"]}},"1639446":{"d":"2026-12-22","r":{"1":["American Style","T Eaves"],"2":["Archer Royal","Conor Whiteley"],"3":["Tarkhan","William Carver"],"4":["Yes I'm Mali","Mark Winn"],"5":["Lipsink","Alistair Rawlinson"],"6":["Artagnan","Billy Loughnane"],"7":["Akirra","George Wood"],"8":["Mumayaz","K T O'Neill"]}},"1639447":{"d":"2026-12-22","r":{"1":["Stanage","Joanna Mason"],"2":["Giorgio M","Hope Regan"],"3":["Marlborough Place","Taryn Langley"],"4":["Stratocracy","D Egan"],"5":["Follow Your Heart","Billy Loughnane"],"6":["City Cyclone","William Carson"],"7":["Knowledge","Isobelle Chalmers"],"8":["Variety Act","L Morris"],"9":["Mighty Vega","K T O'Neill"]}},"1639448":{"d":"2026-12-22","r":{"1":["A Lott Of Kane","Joey Haynes"],"2":["Dontwaste A Moment","T Eaves"],"3":["Little Jaybee","Billy Loughnane"],"4":["Showtime Mahomes","Oliver Stammers"],"5":["Midnight Call","Darragh O'Sullivan"],"6":["Mayflyer","Zak Wheatley"],"9":["Enjoy The Night","Cieren Fallon"],"10":["Kipp Kelly","Joanna Mason"],"11":["Harry Mole","D Egan"]}},"1639449":{"d":"2026-12-22","r":{"1":["Pappa Louis","Billy Loughnane"],"2":["Three Dons","Molly Gunn"],"3":["Fram Castle","Alexandra Egan"],"4":["Tassarolo","Cieren Fallon"],"5":["Spooky Wooky","Aiden Brookes"],"6":["Stitching Wheel","L Morris"],"7":["Sneaky Blinder","William Carson"],"8":["Abila","K T O'Neill"],"9":["Stopherandgo","Ethan Tindall"]}}}''')
#: tag id: pattern, on lower-case text
TAGS = {
 "worked_up": r"\bsweat|on (?:his|her|its) toes|\bcoltish\b|edgy|worked up|fractious|unruly|restless|upset in (?:the )?stalls",
 "reluctant_load": r"reluctant to (?:go|enter|load)|refused to enter|difficult to load|loaded with",
 "hood_to_post": r"hood to (?:post|start)|hooded to post", "to_post_early": r"(?:to post early|early to post|taken down early|mounted (?:in chute|on course|outside))",
 "reared": r"\breared|\breared up", "slow_away": r"slowly away|\bdwelt\b|missed (?:the )?break|started slowly|slow(?:ly)? into stride|\bs(?:low)? start\b|lost ground start|started (?:very )?slowly|slow to break|last to break|not recover",
 "awkward_start": r"awkward(?:ly)? (?:start|leaving|away|from)|stumbled (?:start|leaving)|whipped round|went (?:left|right) start|veered (?:left|right) (?:start|leaving)|jinked",
 "broke_well": r"broke (?:well|smartly|fast|best|quickly)|(?:quickly|smartly|fast) away|away well",
 "sent_forward": r"pushed along to (?:lead|get|go)|driven to lead|ridden to lead early|soon led|bustled along|sent forward|rushed up",
 "taken_back": r"taken back|dropped in|steadied(?: start)?|waited with|restrained|held up|settled in (?:rear|last)",
 "covered_up": r"\bcover\b|covered up", "settled": r"\bsettled\b",
 "led": r"\bled\b|made (?:all|most|virtually all|nearly all)|made running|in front|disputed? lead|joint led",
 "disputes_lead": r"disputed? (?:the )?lead|with (?:the )?leader|pressed (?:the )?leader|joined leader|vied for lead|every inch",
 "prominent": r"\bprominent|\bhandy\b|front rank|(?:chased|tracked|chasing|tracking) (?:the )?(?:leaders?|winner|(?:leading|front|clear) (?:pair|trio|leader))|tracked (?:leaders?|winner|pair)|close up|in touch|raced (?:in )?(?:2nd|second|3rd|third)",
 "midfield": r"mid[- ]?field|mid[- ]?division", "rear": r"\b(?:in|towards|toward) (?:the )?rear\b|\bbehind\b|^rear|always (?:in )?rear|off the pace|lost touch|in last|last pair",
 "raced_keenly": r"\bkeen|pulled hard|took (?:a )?(?:strong|keen|good|fierce) hold|raced freely|ran freely|over-?raced|failed to settle",
 "wide": r"\bwide\b|widest|no cover", "travelled": r"travell?ed (?:well|strongly|smoothly|easily|best|ok|powerfully)|going (?:well|easily)|on (?:the )?bridle|cantering",
 "headway": r"headway|progress|closed|crept|moved up|made (?:up )?ground|improved|went (?:2nd|second|3rd|third)", "pushed_along": r"pushed along|niggled|nudged|shaken up|pushed out|\bpushed\b",
 "ridden_along": r"\bridden\b|\brdn\b|\bdriven\b|hard ridden|under pressure|off (?:the )?bridle|scrubbed|\beffort\b", "whip": r"\bwhip\b", "quickened": r"(?<!not )quickened|kicked (?:clear|on)|drew clear|burst clear|soon clear",
 "short_of_room": r"short of room|no (?:clear )?run\b|not clear run|denied|no room|not much room|tightened|squeezed|blocked|nowhere to go|waited for", "hampered": r"hampered|checked|snatched up|interference|clipped heels|badly placed",
 "bumped": r"bump|barged|collided", "switched": r"switched|angled|manoeuvred", "carried": r"carried (?:left|right|wide)",
 "hung": r"\bhung\b|hanging|edged (?:left|right)|drifted|lugged|wandered|jumped (?:left|right)", "unbalanced": r"unbalanced|lost (?:its|his|her)? ?action|green|ran about|changed legs|head (?:high|carriage)",
 "took_lead": r"\bled (?:over |inside |entering |approaching |well inside |just over |close |towards |near |final |last |post|on line|\d)|soon led|regained lead|got up", "headed": r"\bheaded\b|collared|caught|just failed",
 "lost_place": r"lost (?:place|position)|dropped (?:to rear|back|away|out)|outpaced|lost pace|lost (?:2nd|3rd|4th|second|third|fourth)", "outpaced": r"outpaced|tapped for (?:toe|speed)|lost pace",
 "stayed_on": r"(?:stayed|kept|ran|plugged|kept|battled) on|finished (?:well|strongly|fast|best)|never nearer|nearest finish", "one_pace": r"one[- ]paced?|same pace|no (?:further )?impression|no extra|unable to quicken|no more|not quicken|\bheld\b(?! up)",
 "never_involved": r"never (?:a |any )?(?:factor|threat|danger|on terms|involved|near|able to challenge|troubled|in contention|reached|showed|better|landed|going|pace)|no (?:threat|chance|match|telling)|not (?:trouble|reach|pace|match)",
 "no_response": r"no response|found (?:little|nothing|less)|little response|not respond", "raced_side": r"(?:raced|towards|on|stayed) (?:the |towards )?(?:centre|far side|near side|stands?.? side|far rail|stands?.? rail)",
 "weakened": r"weakened|faded|tired|tailed off|\bbeaten\b|stopped quickly|no danger|struggling", "eased": r"\beased\b|heavily eased|not persevered", "rallied": r"rallied|came again|fought back|battled", "idled": r"\bidled|\bidling|pricked",
 "every_chance": r"every chance|ev ch|challenged|joined leader", "unlucky": r"unlucky|eyecatch|should have", "hands_heels": r"hands and heels|not knocked about|tenderly|not given a hard|easily|cosily|readily|comfortably|not hard ridden|in hand",
 "mistake": r"mistake|blunder|not fluent|hit (?:\d|fence|hurdle|the)|jumped (?:slowly|poorly|badly|awkwardly|big)|stumbled|pecked", "fell_or_stopped": r"\bfell\b|unseated|pulled up|brought down|slipped up|refused|ran out",
 "problem_after": r"\blame\b|\bbled\b|blood vessel|lost (?:a )?shoe|saddle slipped|\bvet\b|dismounted|irregular heart|unsound|finished sore",
}
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9/' -]", " ", s)).strip()
OUT = re.compile(r"(final|last|(?:(\d+)(?:(?: |-)?1/2)?|half a|one|two|three|four)) ?(?:f\b|furlongs?\b|fg\b)")
W = dict(one=1, two=2, three=3, four=4, final=1, last=1)

def furlongs(text):
    m = OUT.search(text)
    if not m: return None
    v = float(m[2]) if m[2] else W.get(m[1], .5); return v if v <= 20 else None

def main(db="horse_racing.db"):
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    d = pd.read_sql_query("""SELECT race_date, race_time, track, horse_name, race_type, surface_type, race_code, comment FROM race_results
                             WHERE race_date NOT IN ('2026-12-21','2026-12-22')""", conn)
    n = len(d); d = d.drop_duplicates(["race_date", "race_time", "track", "horse_name"]); dup = n - len(d)
    c = d.comment.fillna("").astype(str).str.strip(); has = c.str.len() > 3
    print(f"== 1. rows {n:,}, duplicates dropped {dup:,}, no comment dropped {int((~has).sum()):,}, comments kept {int(has.sum()):,}; dates {d.race_date.min()} to {d.race_date.max()}")
    y = d.assign(year=d.race_date.str[:4], has=has); print(y.groupby("year").has.agg(["size", "sum"]).to_string())
    for k in ("race_code", "surface_type", "race_type"): print(y.groupby(y[k].fillna("<null>")).has.agg(["size", "sum"]).sort_values("size", ascending=False).head(14).to_string())
    d = d[has]; low = c[has].str.lower(); flat = ~(d.race_type.fillna("") + " " + d.race_code.fillna("")).str.contains("hurdle|chase|nh|jump|bumper|national hunt", case=False)
    print(f"flat comments {int(flat.sum()):,}, jumps and bumpers {int((~flat).sum()):,}; words a comment, quartiles {low.str.count(' ').add(1).quantile([.25, .5, .75]).tolist()} ({time.time()-t0:.0f}s)")
    w = d[flat & d.track.fillna("").str.contains("wolverhampton", case=False)]; print(f"Wolverhampton flat comments {len(w):,}, races {len(w.drop_duplicates(['race_date', 'race_time'])):,}; from 2021 {int((w.race_date >= '2021').sum()):,}")
    # --- 2 and 3: flat comments only
    low = low[flat]; N = len(low); grams = collections.Counter(); place = collections.Counter(); left = collections.Counter(); rx = {k: re.compile(v) for k, v in TAGS.items()}
    seen = collections.Counter(); tplace = collections.Counter(); far = collections.defaultdict(collections.Counter); none = 0; clauses = covered = 0; cache = {}
    for text in low:
        parts = [clean(p) for p in re.split(r"[,.;:()]| - ", text)]; parts = [p for p in parts if p]; k = len(parts); g = {}; tg = {}
        for i, p in enumerate(parts):
            where = i / max(1, k - 1)
            if p not in cache:
                w = p.split(); cache[p] = ([t for t, r in rx.items() if r.search(p)], [" ".join(w[a:a + m]) for m in (1, 2, 3, 4) for a in range(len(w) - m + 1)], furlongs(p), len(w))
                if len(cache) > 1_500_000: cache.clear(); w = p.split(); cache[p] = ([t for t, r in rx.items() if r.search(p)], [" ".join(w[a:a + m]) for m in (1, 2, 3, 4) for a in range(len(w) - m + 1)], furlongs(p), len(w))
            ts, gs, f, m = cache[p]; clauses += 1; covered += bool(ts)
            if not ts and m <= 4: left[p] += 1
            for x in gs: g.setdefault(x, where)
            for t in ts:
                if t not in tg:
                    tg[t] = where
                    if f is not None: far[t][f] += 1
        for x, w_ in g.items(): grams[x] += 1; place[x] += w_
        for t, w_ in tg.items(): seen[t] += 1; tplace[t] += w_
        none += not tg
        if len(grams) > 6_000_000:                      # keep memory bounded: drop what has been said once or twice
            for x in [x for x, v in grams.items() if v < 3]: del grams[x], place[x]
    print(f"\n== 3. tags on {N:,} flat comments: {none:,} ({none/N:.1%}) with no tag; {covered:,} of {clauses:,} clauses ({covered/clauses:.1%}) covered ({time.time()-t0:.0f}s)")
    print("tag|comments|share|mean place in comment|times with a distance|median furlongs out|share of distances at 5f or more, 4, 3, 2, 1, under 1")
    for t, v in seen.most_common():
        e = sorted(far[t].elements()); print(f"{t}|{v}|{v/N:.4f}|{tplace[t]/v:.2f}|{len(e)}|{e[len(e)//2] if len(e) >= MIN else '-'}|" + ("-" if len(e) < MIN else ",".join(f"{sum(a <= z < b for z in e)/len(e):.2f}" for a, b in ((5, 99), (4, 5), (3, 4), (2, 3), (1, 2), (0, 1)))))
    print("never seen:", [t for t in TAGS if t not in seen]); print(f"\nclauses with no tag, {MIN}+ comments"); print("; ".join(f"{x}|{v}" for x, v in left.most_common(500) if v >= MIN))
    print(f"\n== 2. phrases, {MIN}+ comments: phrase|comments|mean place"); last = {}
    for m, top in ((1, 350), (2, 500), (3, 450), (4, 250)): print(f"-- {m} words"); print("; ".join(f"{x}|{v}|{place[x]/v:.2f}" for x, v in [z for z in grams.most_common() if z[0].count(' ') == m - 1][:top] if v >= MIN))
    context(conn)

def context(conn):
    norm = lambda s: re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", str(s).lower())); yard = lambda s: str(s or "").strip().lower()
    names = {norm(h[0]) for v in CARDS.values() for h in v["r"].values()}
    allh = [r[0] for r in conn.execute("SELECT DISTINCT horse_name FROM race_results")]; mine = [h for h in allh if norm(h) in names]
    q = ",".join("?" * len(mine)); cols = "race_date, race_time, track, horse_name, horse_age, horse_sex, headgear, trainer, jockey_name, career_runs, days_since_lr, stallion"
    h = pd.read_sql_query(f"SELECT {cols} FROM race_results WHERE horse_name IN ({q}) AND race_date <> '2026-12-21' ORDER BY race_date, race_time", conn, params=mine); h["k"] = h.horse_name.map(norm)
    print(f"\n== 4. context: {len(names)} runners, {h.k.nunique()} found, {len(h):,} rows; last date in the database {conn.execute('SELECT max(race_date) FROM race_results').fetchone()[0]}")
    for race, v in CARDS.items():
        for cloth, (name, jockey) in v["r"].items():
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
    main(*sys.argv[1:]); print(f"done in {time.time()-t0:.0f}s")
