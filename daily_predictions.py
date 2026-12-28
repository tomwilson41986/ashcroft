"""
Daily Predictions Pipeline.

Pulls today's racecards from horseracebase.com, builds historical features
for each declared runner, runs predictions through the trained model,
and emails the results.

Usage:
    python daily_predictions.py                    # Run for today
    python daily_predictions.py --date 2026-03-10  # Run for a specific date
    python daily_predictions.py --dry-run          # Skip email, print to stdout

Environment variables (in .env):
    HRB_USERNAME        - horseracebase.com login
    HRB_PASSWORD        - horseracebase.com password
    SMTP_HOST           - SMTP server (default: smtp.gmail.com)
    SMTP_PORT           - SMTP port (default: 587)
    SMTP_USERNAME       - Email sender address
    SMTP_PASSWORD       - Email password / app password
"""

import argparse
import csv
import io
import json
import logging
import os
import re
import smtplib
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from betfair_client import BetfairClient, BetfairAPIError, match_runner_name
from model.benter_blend import BenterBlender
from model.custom_metrics import CustomMetricsEngine
from model.overlay_detector import OverlayDetector
from model.prerace_builder import PreRaceBuilder
from model.probability_model import FundamentalModel

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "horse_racing.db")
MODEL_DIR = os.path.join(SCRIPT_DIR, "data", "models")
RACECARD_DIR = os.path.join(SCRIPT_DIR, "csv", "racecards")

BASE_URL = "https://www.horseracebase.com"
LOGIN_URL = f"{BASE_URL}/horseracebase_login.php"
RESULTS_URL = f"{BASE_URL}/horse-racing-results.php"
TODAY_URL = f"{BASE_URL}/horse-racing-today.php"
CSV_URL = f"{BASE_URL}/excelresults.php"

RECIPIENT_EMAIL = "racingsquared@gmail.com"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(SCRIPT_DIR, "daily_predictions.log")
        ),
    ],
)
log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Step 1 & 2: Pull racecards from horseracebase.com
# ------------------------------------------------------------------

def create_session() -> requests.Session:
    """Create an HTTP session with browser-like headers."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-GB,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
    })
    return session


# Waits before each further login attempt. The 06:00 run of 29 Sep 2026 was given a
# login page without its form, once, and priced nothing; the same page was whole
# half an hour later.
LOGIN_WAITS = (30, 60, 120)
_TRY_AGAIN = object()


def login(session: requests.Session, waits=LOGIN_WAITS) -> str | None:
    """Log in to horseracebase.com. Returns user ID on success.

    A page without its form, a request that fails or a missing user ID is tried
    again after each wait in `waits`; credentials the site rejects are not."""
    username = os.getenv("HRB_USERNAME")
    password = os.getenv("HRB_PASSWORD")

    if not username or not password:
        log.error(
            "HRB_USERNAME and HRB_PASSWORD environment variables must be set"
        )
        return None

    for attempt, wait in enumerate((*waits, None), start=1):
        outcome = _login_once(session, username, password)
        if outcome is not _TRY_AGAIN:
            return outcome
        if wait is None:
            log.error(f"Login failed after {attempt} attempts")
            return None
        log.warning(f"Login attempt {attempt} failed; trying again in {wait}s")
        time.sleep(wait)


def _login_once(session: requests.Session, username: str, password: str):
    """One login: the user ID, None if the credentials are rejected, else _TRY_AGAIN."""
    try:
        # Get CSRF token from the login page
        resp = session.get(LOGIN_URL)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        csrf_input = (soup.find("input", {"name": "csrf_token"})
                      or soup.find("input", {"name": "CSRFtoken"}))
        if not csrf_input:
            title = soup.title.get_text(" ", strip=True)[:80] if soup.title else ""
            log.error(f"Could not find CSRF token on page "
                      f"(HTTP {resp.status_code}, {len(resp.text)} bytes, title {title!r})")
            return _TRY_AGAIN

        # Post login back to the login page
        resp2 = session.post(LOGIN_URL, data={
            "login": username,
            "password": password,
            csrf_input.get("name"): csrf_input.get("value"),
        })
        resp2.raise_for_status()

        if "not recognised" in resp2.text.lower():
            log.error("Login failed: credentials not recognised")
            return None

        # Get user ID from results page
        resp3 = session.get(RESULTS_URL)
        soup3 = BeautifulSoup(resp3.text, "lxml")
        user_input = soup3.find("input", {"name": "user"})
        if not user_input:
            log.error("Login failed: could not find user ID")
            return _TRY_AGAIN
    except requests.RequestException as e:
        log.error(f"Login request failed: {e}")
        return _TRY_AGAIN

    user_id = user_input.get("value")
    log.info(f"Logged in successfully (user_id={user_id})")
    return user_id


def download_racecard_csv(
    session: requests.Session, user_id: str, target_date: date
) -> str | None:
    """Download racecard CSV for a given date via the CSV export endpoint.

    Tries the same excelresults.php endpoint used for historical results,
    as HRB uses the same format for today's declared runners.
    """
    racedate = f"{target_date.year}-{target_date.month}-{target_date.day}"

    resp = session.post(CSV_URL, data={
        "csv": "1",
        "user": user_id,
        "racedate": racedate,
    })
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "")
    if not resp.text.strip():
        return None

    # Check if we got valid CSV data (header row should contain 'horse_name')
    first_line = resp.text.strip().split("\n")[0].lower()
    if "horse_name" in first_line or "racedate" in first_line:
        log.info(f"Downloaded racecard CSV ({len(resp.text)} bytes)")
        return resp.text

    return None


#: the one-day page's info line ("Class 1, 2m½f , Good To Soft, 4yo+, Win: £84405"): the ages or the prize, which no race's name carries
_CARD_INFO = re.compile(r"Win:\s*£|\b\d+yo\b")
#: the page's date as it stands above a course's first race ('Sat 21st Nov 2026')
_CARD_DATE = re.compile(r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\s+\d{1,2}(st|nd|rd|th)\s+[A-Z][a-z]+\s+\d{4}")
#: 'on': a race's name is read whole, a grade or a going's word in it or not (ledger card-race-facts-1225).
#: Set in every run that prices a card since 25 Dec 2026 (the owner: "Switch on name fix"); unset, the reader is as it was
CARD_NAMES_ENV = "CARD_RACE_NAMES"


def scrape_racecard_html(
    session: requests.Session, target_date: date, keep_withdrawn: bool = False
) -> pd.DataFrame | None:
    """Scrape today's racecards from the onedayracecards.php page.

    This page contains all races for the day in structured tables,
    each preceded by span elements with race metadata (time, track,
    class, distance, going, prize money). The horses on it that are not
    running (declared_runners) are left out unless keep_withdrawn.
    """
    names_whole = os.getenv(CARD_NAMES_ENV, "").strip().lower() in ("1", "on", "yes")
    log.info("Attempting HTML racecard scrape from onedayracecards.php...")
    racecard_url = f"{BASE_URL}/onedayracecards.php"
    resp = session.get(racecard_url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    all_runners = []
    race_count = 0

    # Find race tables: those whose first row starts with 'No.'
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        header_cells = rows[0].find_all(["td", "th"])
        header_texts = [c.get_text(strip=True) for c in header_cells]
        if not header_texts or header_texts[0] != "No." or len(header_texts) < 8:
            continue

        # Build column index from header
        col_idx = {}
        for i, h in enumerate(header_texts):
            col_idx[h] = i

        # Extract race metadata from preceding span elements
        track = ""
        race_time = ""
        going = ""
        race_class = ""
        race_distance = ""
        prize_money = ""
        num_runners_declared = 0
        race_name = ""

        prev_spans = []
        prev = table.find_previous_sibling()
        while prev and len(prev_spans) < 5:
            if prev.name == "span":
                prev_spans.insert(0, prev.get_text(strip=True))
            elif prev.name == "table":
                break
            prev = prev.find_previous_sibling()

        for span_text in prev_spans:
            # Pattern: "1.20 Cheltenham(11 runners)"
            time_track = re.match(
                r"(\d{1,2}\.\d{2})\s+(.+?)(?:\((\d+)\s*runners?\))?$",
                span_text,
            )
            if time_track:
                race_time = time_track.group(1).replace(".", ":")
                track = time_track.group(2).strip()
                if time_track.group(3):
                    num_runners_declared = int(time_track.group(3))
                continue

            # Pattern: "Class 1, 2m½f , Good To Soft, 4yo+, Win: £84405"
            info_match = re.match(
                r"(?:(?:Grade\s*\d|Class\s*\d)[^,]*)?,?\s*(.*)", span_text
            )
            class_match = re.search(r"(Grade\s*\d|Class\s*\d)", span_text, re.I)
            if class_match:
                race_class = class_match.group(1)

            going_match = re.search(
                r"(Heavy|Soft|Good To Soft|Good To Firm|Good|Firm|Hard|"
                r"Standard To Slow|Standard|Slow|Yielding)",
                span_text, re.I,
            )
            if going_match:
                going = going_match.group(1)

            dist_match = re.search(
                r"(\d+m\S*f?\s*\S*|\d+[½¼¾]?f\S*)", span_text   # '7½f': Chelmsford City, 3 and 10 Dec 2026
            )
            if dist_match:
                race_distance = dist_match.group(1).strip().rstrip(",")

            prize_match = re.search(r"Win:\s*£([\d,]+)", span_text)
            if prize_match:
                prize_money = prize_match.group(1)

            # If no time/track matched, it might be the race name
            if not time_track and not class_match and not going_match:
                race_name = span_text
            elif (names_whole and not time_track and not _CARD_INFO.search(span_text)
                  and (not race_name or _CARD_DATE.fullmatch(race_name))):
                # a name with a grade ('... Novices Chase (Grade 2)') or a going's word in it ('... Goodwood ...') is a
                # name too: refused, it left the page's date in its place and a jumps race was typed as a flat one.
                # A name found already is never replaced
                race_name = span_text

        # Determine if this race has a 'Stall' column (flat races)
        has_stall = "Stall" in col_idx

        # Parse runner rows
        race_runners = []
        for row in rows[1:]:  # Skip header
            cells = row.find_all(["td", "th"])
            cell_texts = [c.get_text(strip=True) for c in cells]

            if len(cell_texts) < 8:
                continue

            # Skip rows where first cell is not a number (e.g. stallion notes)
            if not cell_texts[0].isdigit():
                continue

            runner = {
                "race_date": target_date.isoformat(),
                "race_time": race_time,
                "track": track,
                "going_description": going,
                "race_class": race_class,
                "race_distance": race_distance,
                "prize_money": prize_money,
                "race_name": race_name,
            }

            # Parse by known column positions
            if "No." in col_idx:
                runner["stall"] = _safe_int(cell_texts[col_idx["No."]])
            if "Horse" in col_idx:
                runner["horse_name"] = cell_texts[col_idx["Horse"]]
                runner.update(parse_horse_title(cells[col_idx["Horse"]].get("title")))
            if "Age" in col_idx:
                runner["horse_age"] = _safe_int(cell_texts[col_idx["Age"]])
            if "Weight" in col_idx:
                weight_match = re.match(
                    r"^(\d{1,2})-(\d{1,2})$",
                    cell_texts[col_idx["Weight"]],
                )
                if weight_match:
                    stones = int(weight_match.group(1))
                    lbs = int(weight_match.group(2))
                    runner["pounds"] = stones * 14 + lbs
            if "Jockey" in col_idx:
                runner["jockey_name"] = cell_texts[col_idx["Jockey"]]
            if "Trainer" in col_idx:
                runner["trainer"] = cell_texts[col_idx["Trainer"]]
            if "OR" in col_idx:
                runner["official_rating"] = _safe_int(cell_texts[col_idx["OR"]])
            if "Headgear" in col_idx:
                runner["headgear"] = cell_texts[col_idx["Headgear"]]
            if "Days" in col_idx:
                days_text = cell_texts[col_idx["Days"]]
                if days_text.isdigit():
                    runner["days_since_lr"] = int(days_text)
            if has_stall and "Stall" in col_idx:
                runner["stall"] = _safe_int(cell_texts[col_idx["Stall"]])
            if "Odds" in col_idx:
                price = parse_odds_text(cell_texts[col_idx["Odds"]])
                if price is not None:
                    runner["odds"] = price

            if runner.get("horse_name"):
                race_runners.append(runner)

        # Set number of runners for this race
        num_runners = len(race_runners)
        for r in race_runners:
            r["number_of_runners"] = num_runners

        all_runners.extend(race_runners)
        race_count += 1

    if not all_runners:
        return None

    df = pd.DataFrame(all_runners)
    log.info(f"Scraped {len(df)} runners from {race_count} races")
    return df if keep_withdrawn else declared_runners(df)


# A withdrawn horse can stay on horseracebase's card with its jockey blanked (the
# jockey link points at id 0, sometimes with the claim left beside it: "(7)"), and
# an Irish reserve shows RESERVE there until it gets into the race. Neither is a
# runner, and priced as one it takes its share of the race's book from the horses
# that do run: on 29 Sep 2026 four withdrawn horses stayed on the card all morning,
# priced at up to 3/1, beside three reserves at 06:43.
_CLAIM = re.compile(r"\(\s*\d+\s*\)")
_NOT_A_JOCKEY = {"", "NR", "N/R", "NON RUNNER", "NON-RUNNER"}


def card_status(jockey) -> str:
    """'runner', 'withdrawn' (the card names no jockey) or 'reserve', from a card row's jockey."""
    text = jockey.strip().upper() if isinstance(jockey, str) else ""
    if "RESERVE" in text:
        return "reserve"
    return "withdrawn" if _CLAIM.sub("", text).strip() in _NOT_A_JOCKEY else "runner"


def declared_runners(card: pd.DataFrame, quiet: bool = False) -> pd.DataFrame:
    """The card without the horses on it that are not running: withdrawn (no jockey) and reserves
    not yet in, each race's field counted again. Logs each unless quiet.

    A card with no jockey column is returned as it is, and so is one that names no jockey at all
    or, 20 runners or more, none for most of them: that is a card in another format, not a
    morning of withdrawals (a day's card loses one to five in a hundred)."""
    if card is None or card.empty or "jockey_name" not in card.columns:
        return card
    status = card["jockey_name"].map(card_status)
    out_of_it = status.ne("runner")
    n_out = int(out_of_it.sum())
    if n_out == len(card) or (len(card) >= 20 and n_out > len(card) / 2):
        log.warning(f"Card: {n_out} of {len(card)} runners without a jockey; "
                    "read as a different card format, nothing left out")
        return card
    if not quiet:
        for kind, what in (("withdrawn", "withdrawn (no jockey)"), ("reserve", "reserves not yet in")):
            gone = card[status.eq(kind)]
            if len(gone):
                log.info(f"Card: {len(gone)} {what} left out: " + "; ".join(
                    f"{r.race_time} {r.track} {r.horse_name}" for r in gone.itertuples()))
    out = card[~out_of_it].copy()
    if "number_of_runners" in out.columns and {"race_time", "track", "horse_name"} <= set(out.columns):
        out["number_of_runners"] = out.groupby(["track", "race_time"])["horse_name"].transform("size")
    return out.reset_index(drop=True)


# The horse cell's tooltip on the HTML card, the only pedigree the card carries:
# 'Bay, Female, Stallion - Blue Point (IRE), Dam - Rue De Russie (IRE)'.
_HORSE_TITLE = re.compile(r"^\s*(?P<colour>[^,]+),\s*(?P<sex>Male|Female)\s*,\s*Stallion\s*-\s*(?P<sire>.+?)\s*,"
                          r"\s*Dam\s*-\s*(?P<dam>.+?)\s*$", re.I)


def parse_horse_title(title: str | None) -> dict:
    """The sire, dam and sex in the card's horse tooltip, as card_* fields ({} when it has none).

    A debutant has no earlier rows to take its pedigree from, so without these it
    reached the model with no sire, damsire or sex although training always had
    them: on the parity days that moved its price by a mean 0.26 in log terms
    against training's (model/card_enrich.py fills from them).

        'Bay, Male, Stallion - Harry Angel (IRE), Dam - Twist n Shake'
            -> {'card_stallion': 'Harry Angel (IRE)', 'card_dam': 'Twist n Shake', 'card_sex': 'Male'}
    """
    m = _HORSE_TITLE.match(title or "")
    if not m:
        return {}
    return {"card_stallion": m["sire"], "card_dam": m["dam"], "card_sex": m["sex"].title()}


def parse_odds_text(text: str | None) -> float | None:
    """A racecard price as a decimal, or None when there isn't one.

    This is the only early price the system captures. `race_results.odds` is
    the returned SP -- a closing price -- so closing-line value cannot be
    measured from the database at all; it has to accrue forward from what the
    card showed when the prediction was made. That makes the coverage of this
    parse the coverage of the whole CLV measurement, and the previous version
    read only a bare ``4/1``: it dropped evens, the favourite markers the card
    puts on the shortest runner, and anything already decimal. Every one of
    those is a price, and each silently became a missing row.

        4/1 -> 5.0     11/8 -> 2.375   Evs / EVS / Evens -> 2.0
        4/1F -> 5.0    9/2JF -> 5.5    5.5 -> 5.5        SP / - / "" -> None
    """
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    t = re.sub(r"\s*(?:C|J|CJ|JC)?F$", "", t, flags=re.I)   # favourite markers
    t = t.strip()
    if not t or t.upper() in {"SP", "NR", "-", "N/A"}:
        return None
    if re.fullmatch(r"ev(?:s|ens)?", t, flags=re.I):
        return 2.0
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", t)
    if m:
        den = int(m.group(2))
        return int(m.group(1)) / den + 1 if den else None
    try:
        v = float(t)
    except ValueError:
        return None
    return v if v > 1.0 else None


def _safe_int(text: str) -> int | None:
    """Convert text to int, returning None if not a valid integer."""
    try:
        return int(text)
    except (ValueError, TypeError):
        return None


def save_racecard_csv(csv_text: str, target_date: date) -> str:
    """Save racecard CSV to disk and return the file path."""
    os.makedirs(RACECARD_DIR, exist_ok=True)
    filepath = os.path.join(
        RACECARD_DIR, f"racecard_{target_date.isoformat()}.csv"
    )
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(csv_text)
    log.info(f"Saved racecard CSV to {filepath}")
    return filepath


def parse_racecard_csv(csv_text: str) -> pd.DataFrame:
    """Parse the racecard CSV into a DataFrame."""
    df = pd.read_csv(io.StringIO(csv_text))

    # Normalise column names to match our DB schema
    col_map = {
        "racedate": "race_date",
        "racetime": "race_time",
        "race_distance": "race_distance",
        "going_description": "going_description",
        "horse_name": "horse_name",
        "jockey_name": "jockey_name",
        "trainer": "trainer",
        "horse_age": "horse_age",
        "pounds": "pounds",
        "stall": "stall",
        "official_rating": "official_rating",
        "number_of_runners": "number_of_runners",
        "race_class": "race_class",
        "prize_money": "prize_money",
        "Dist_Furlongs": "dist_furlongs",
        "BFSP": "bfsp",
        "odds": "odds",
        "track": "track",
        "Headgear": "headgear",
        "dayssincelr": "days_since_lr",
        "careerruns": "career_runs",
        "stallion": "stallion",
        # the results export's name for the dam's sire; without it a debutant's damsire
        # features are blank on the CSV path (model/card_enrich.py can only fill them
        # from the horse's own earlier runs). MedianOR is left for card_enrich to derive,
        # because the table stores a median ending in .5 as missing.
        "damstallion": "dam_stallion",
        "surfacetype": "surface_type",
        "HorseSex": "horse_sex",
        "RaceType": "race_type",
        "CardNo": "card_no",
        "StallPositioning": "stall_positioning",
        "TrackDirection": "track_direction",
        "RailMove": "rail_move",
        "MaxORinRace": "max_or_in_race",
    }

    renamed = {}
    for old, new in col_map.items():
        if old in df.columns:
            renamed[old] = new
    df = df.rename(columns=renamed)

    # Ensure numeric columns
    for col in [
        "number_of_runners", "horse_age", "pounds", "stall",
        "official_rating", "dist_furlongs", "odds", "bfsp",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ------------------------------------------------------------------
# The night before: tomorrow's card from the 48-hour declarations
# ------------------------------------------------------------------
# The owner, 4 Nov 2026: "Run predictions by night before so we are ready to act then if needed". The one-day card
# page (onedayracecards.php) is always today's, whatever it is asked (scripts/hrb_card_probe.py, 4 Nov). Tomorrow's
# card is on the 48-hour declarations page (horse-racing-today.php?showearly=1, dated "5th November 2026" at 07:05
# UTC on 4 Nov), one page a race (?earlyraceid=N), with the same runners' columns written a little differently:
# A/S "3yo G" for the one-day page's Age "3", W/HG "9-4 CkPc 1 TT" for Weight "9-4" and Headgear "CkPcTT", D for
# Days, the info line "1m2f  (2200 yards) Class 6, Standard, 3yo+, Win: £3140 Avg OR ..." for "Class 6, 1m2f ,
# Standard, 3yo+, Win: £3140", and the tooltip with ", Owner - ..., Foal Date - ..." after the dam. Each race page
# is rewritten into the one-day page's layout and read by the one-day page's own parser, so the night-before card is
# read by the same code as the morning's.
EARLY_INDEX = "horse-racing-today.php?showearly=1"
_ONE_DAY_HEAD = ["No.", "Form", "Days", "Horse", "Age", "Weight", "Headgear", "Jockey", "Trainer", "Stall", "Miles",
                 "OR", "Odds", "HRB Total", "CD", "S"]
_EARLY_FOR = {"No.": "No.", "Form": "Form", "Days": "D", "Horse": "Horse", "Jockey": "Jockey", "Trainer": "Trainer",
              "Stall": "Stall", "Miles": "Miles", "OR": "OR", "Odds": "Odds", "HRB Total": "HRB", "CD": "CD", "S": "S"}
_ORDINAL_DATE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)\s+([A-Z][a-z]+)\s+(\d{4})")


def uk_today() -> date:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/London")).date()


def early_headgear(tokens: list[str]) -> str:
    """The 48-hour page's headgear words ('CkPc 1 TT': the 1 marks a first time) as the one-day page writes
    them ('CkPcTT'; a hood with blinkers 'H+B')."""
    gear = [t for t in tokens if not t.isdigit()]
    if "Hood" in gear and "Blnk" in gear:
        gear = ["H+B"] + [g for g in gear if g not in ("Hood", "Blnk")]
    return "".join(gear)


def early_info_line(text: str) -> str:
    """'1m2f  (2200 yards) Class 6, Standard, 3yo+, Win: £3140 Avg OR : 51 ...' -> 'Class 6, 1m2f , Standard,
    3yo+, Win: £3140' (the one-day page's order, which its parser reads)."""
    t = re.sub(r"\s+", " ", text).strip()
    m = re.match(r"(?P<dist>\S+)\s*(?:\(\d+\s*yards\))?\s*(?P<rest>.*)$", t)
    if not m:
        return t
    rest = re.split(r"\s+Avg OR\b|\s+Left Handed|\s+Right Handed|\s+Stall Positioning", m["rest"])[0].strip()
    cls = re.match(r"((?:Class|Grade)\s*\d[^,]*),\s*(.*)$", rest)
    if cls:
        return f"{cls.group(1)}, {m['dist']} , {cls.group(2)}"
    return f"{m['dist']} , {rest}"


def early_race_to_one_day(page_html: str, race_name: str = "") -> str:
    """One 48-hour race page as the one-day page writes a race: its spans (time and course, the name, the info
    line) and its runners' table in the one-day columns. '' when the page has no runners' table."""
    from html import escape
    soup = BeautifulSoup(page_html, "lxml")
    head_line = info = ""
    for sp in soup.find_all("span"):
        tx = sp.get_text(" ", strip=True)
        if not head_line and re.match(r"\d{1,2}\.\d{2}\s+.+\(\d+\s*runners?\)\s*$", tx):
            head_line = re.sub(r"\s*\((\d+)\s*runners?\)\s*$", r"(\1 runners)", tx)
        elif not info and re.search(r"(Class|Grade)\s*\d|Win:", tx) and re.match(r"\S*\d+[mf]", tx):
            info = early_info_line(tx)
    table = None
    for t in soup.find_all("table"):
        if t.find("table"):
            continue
        first = t.find("tr")
        head = [c.get_text(strip=True) for c in first.find_all(["td", "th"], recursive=False)] if first else []
        if "No." in head and "Horse" in head and "W/HG" in head:
            table = t
            break
    if table is None or not head_line:
        return ""
    rows = table.find_all("tr")
    head = [c.get_text(strip=True) for c in rows[0].find_all(["td", "th"], recursive=False)]
    ix = {h: i for i, h in enumerate(head)}
    out = ["<tr>" + "".join(f"<td>{h}</td>" for h in _ONE_DAY_HEAD) + "</tr>"]
    for r in rows[1:]:
        cells = r.find_all(["td", "th"], recursive=False)
        if len(cells) < len(head) - 1 or not cells[ix["No."]].get_text(strip=True).isdigit():
            continue
        txt = lambda k: cells[ix[k]].get_text(" ", strip=True) if k in ix and ix[k] < len(cells) else ""
        age = re.match(r"(\d+)", txt("A/S"))
        wh = txt("W/HG").split()
        weight = wh[0] if wh and re.fullmatch(r"\d{1,2}-\d{1,2}", wh[0]) else ""
        tds = []
        for h in _ONE_DAY_HEAD:
            if h == "Horse" and "Horse" in ix:
                td = cells[ix["Horse"]]
                title = (td.get("title") or "").split(", Owner - ")[0]
                inner = td.decode_contents()
                tds.append(f'<td title="{escape(title)}">{inner}</td>')
            elif h == "Jockey" and "Jockey" in ix:
                tds.append(f"<td>{cells[ix['Jockey']].decode_contents()}</td>")
            elif h == "Age":
                tds.append(f"<td>{age.group(1) if age else ''}</td>")
            elif h == "Weight":
                tds.append(f"<td>{weight}</td>")
            elif h == "Headgear":
                tds.append(f"<td>{early_headgear(wh[1:])}</td>")
            else:
                tds.append(f"<td>{escape(txt(_EARLY_FOR[h]))}</td>")
        out.append("<tr>" + "".join(tds) + "</tr>")
    name = f"<span>{escape(race_name)}</span>" if race_name else ""
    return f"<span>{escape(head_line)}</span>{name}<span>{escape(info)}</span><table>{''.join(out)}</table>"


def early_card_date(index_html: str) -> date | None:
    m = _ORDINAL_DATE.search(BeautifulSoup(index_html, "lxml").get_text(" "))
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date()
    except ValueError:
        return None


def scrape_early_racecards(session, target_date: date, keep_withdrawn: bool = False, pause: float = 0.5):
    """Tomorrow's card the evening before, from the 48-hour declarations, read by the one-day page's parser.
    None when the page is for another day or holds no race."""
    from urllib.parse import urljoin
    log.info(f"Attempting the 48-hour declarations for {target_date} ({EARLY_INDEX})...")
    url = f"{BASE_URL}/{EARLY_INDEX}"
    resp = session.get(url)
    resp.raise_for_status()
    on = early_card_date(resp.text)
    if on != target_date:
        log.error(f"The 48-hour declarations are for {on}, not {target_date}")
        return None
    races, seen = [], set()
    for a in BeautifulSoup(resp.text, "lxml").find_all("a"):
        h = a.get("href") or ""
        m = re.search(r"earlyraceid=(\d+)", h)
        if not m:
            continue
        text = a.get_text(" ", strip=True)
        if m.group(1) not in seen:
            seen.add(m.group(1))
            races.append([urljoin(url, h), ""])
        if text and not re.fullmatch(r"\d{1,2}\.\d{2}", text):
            races[-1][1] = races[-1][1] or text
    parts = []
    for href, name in races:
        r = session.get(href)
        r.raise_for_status()
        part = early_race_to_one_day(r.text, name)
        if part:
            parts.append(part)
        if pause:
            time.sleep(pause)
    log.info(f"The 48-hour declarations: {len(parts)} of {len(races)} race pages read")
    if not parts:
        return None
    html = "<html><body>" + "".join(parts) + "</body></html>"

    class _Page:
        text = html

        def raise_for_status(self):
            return None

    class _Saved:
        def get(self, _url):
            return _Page()

    return scrape_racecard_html(_Saved(), target_date, keep_withdrawn=keep_withdrawn)


def get_todays_runners(
    session: requests.Session, user_id: str, target_date: date
) -> pd.DataFrame:
    """Get today's declared runners from HRB, trying CSV first then HTML. A day after today (UK) is read from the
    48-hour declarations: the one-day page is always today's."""

    if target_date > uk_today():
        df = scrape_early_racecards(session, target_date)
        if df is not None and len(df) > 0:
            save_racecard_csv(df.to_csv(index=False), target_date)
            return df
        log.error(f"Could not get the night-before card for {target_date}")
        return pd.DataFrame()

    # Attempt 1: CSV download via the export endpoint
    csv_text = download_racecard_csv(session, user_id, target_date)

    if csv_text:
        save_racecard_csv(csv_text, target_date)
        df = declared_runners(parse_racecard_csv(csv_text))
        if len(df) > 0:
            log.info(
                f"Got {len(df)} runners from CSV for {target_date}"
            )
            return df

    # Attempt 2: HTML scrape of the racecard page
    log.info("CSV download returned no data, trying HTML scrape...")
    df = scrape_racecard_html(session, target_date)

    if df is not None and len(df) > 0:
        # Save as CSV for records
        csv_out = df.to_csv(index=False)
        save_racecard_csv(csv_out, target_date)
        return df

    log.error(f"Could not get racecard data for {target_date}")
    return pd.DataFrame()


# ------------------------------------------------------------------
# Step 3: Look up runners and generate historic data
# ------------------------------------------------------------------

def load_historical_data(db_path: str) -> pd.DataFrame:
    """Load all historical race results from the SQLite database."""
    if not os.path.exists(db_path):
        log.error(f"Database not found: {db_path}")
        sys.exit(1)

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT * FROM race_results ORDER BY race_date, race_time", conn
    )
    conn.close()

    df["race_date"] = pd.to_datetime(df["race_date"])
    log.info(f"Loaded {len(df):,} historical rows")
    return df


def build_features_for_runners(
    today_runners: pd.DataFrame,
    historical_df: pd.DataFrame,
    target_date: date,
) -> pd.DataFrame:
    """Calculate custom metrics on history and build features for today's runners.

    Steps:
        1. Run CustomMetricsEngine on the full historical dataset
        2. Build PreRaceBuilder lookups from the enriched history
        3. Build feature vectors for today's declared runners
    """
    # Limit history to last 4 years — sufficient for expanding metrics
    # and dramatically faster than processing the full 15+ year database
    cutoff = pd.Timestamp(str(target_date)) - pd.DateOffset(years=4)
    recent_df = historical_df[historical_df["race_date"] >= cutoff].copy()
    log.info(
        f"  Trimmed history to {len(recent_df):,} rows "
        f"(from {cutoff.date()} onwards, was {len(historical_df):,})"
    )

    log.info("Calculating custom metrics on historical data...")
    engine = CustomMetricsEngine()
    enriched = engine.calculate_all(recent_df)
    log.info(f"  Calculated metrics for {len(enriched):,} rows")

    log.info("Building pre-race feature lookups...")
    builder = PreRaceBuilder(enriched)
    feature_cols = builder.get_feature_columns()

    # Prepare today's runners DataFrame for the builder
    runners = today_runners.copy()

    # Ensure required columns exist with correct names
    if "race_class" in runners.columns:
        # Extract numeric class from strings like "Class 5" or "Grade 1"
        runners["race_class"] = (
            runners["race_class"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
        )
        runners["race_class"] = pd.to_numeric(
            runners["race_class"], errors="coerce"
        )
    if "dist_furlongs" not in runners.columns and "race_distance" in runners.columns:
        runners["dist_furlongs"] = _parse_distance_to_furlongs(
            runners["race_distance"]
        )
    if "going_description" not in runners.columns:
        runners["going_description"] = "Good"

    log.info(
        f"Building features for {len(runners)} runners "
        f"across {runners['track'].nunique() if 'track' in runners.columns else '?'} "
        f"tracks..."
    )
    features_df = builder.build_features(runners, str(target_date))

    # Carry forward identification columns
    id_cols = ["race_date", "race_time", "track", "horse_name"]
    for col in id_cols:
        if col in runners.columns and col not in features_df.columns:
            features_df[col] = runners[col].values

    # Add raceid for per-race normalisation
    if "raceid" not in features_df.columns:
        if "track" in features_df.columns and "race_time" in features_df.columns:
            features_df["raceid"] = (
                str(target_date) + "_"
                + features_df["track"].astype(str) + "_"
                + features_df["race_time"].astype(str)
            )

    return features_df, feature_cols


def _parse_distance_to_furlongs(distance_series: pd.Series) -> pd.Series:
    """Convert distance strings like '2m½f', '2m 4f', or '7f' to furlongs."""
    def convert(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()

        # Replace Unicode fractions
        s = s.replace("½", ".5").replace("¼", ".25").replace("¾", ".75")

        s = s.lower()

        # Try direct numeric
        try:
            return float(s)
        except ValueError:
            pass

        miles = 0
        furlongs = 0.0
        yards = 0

        m_match = re.search(r"(\d+(?:\.\d+)?)\s*m", s)
        if m_match:
            miles = float(m_match.group(1))
        f_match = re.search(r"(\d+(?:\.\d+)?)\s*f", s)
        if f_match:
            furlongs = float(f_match.group(1))
        y_match = re.search(r"(\d+)\s*y", s)
        if y_match:
            yards = int(y_match.group(1))

        total = miles * 8 + furlongs + yards / 220
        return total if total > 0 else np.nan

    return distance_series.apply(convert)


# ------------------------------------------------------------------
# Step 3b: Enrich runners with live Betfair exchange odds
# ------------------------------------------------------------------

def enrich_with_betfair_odds(
    runners: pd.DataFrame,
    target_date: date,
) -> pd.DataFrame:
    """Fetch live Betfair exchange odds and merge into runner data.

    Matches runners by venue + horse name. Adds columns:
    - betfair_back: best available back price
    - betfair_lay: best available lay price
    - betfair_sp_near: projected SP (near side)
    - betfair_last_traded: last matched price
    - betfair_market_id: Betfair market ID for reference

    If BFSP column is missing or empty, fills it with the best back
    price as a live market proxy.

    Args:
        runners: DataFrame of today's runners.
        target_date: Date to query Betfair markets.

    Returns:
        runners DataFrame enriched with Betfair columns.
    """
    # Check credentials
    if not os.getenv("BETFAIR_APP_KEY"):
        log.info("BETFAIR_APP_KEY not set - skipping Betfair odds enrichment")
        return runners

    try:
        client = BetfairClient()
        client.login()
    except BetfairAPIError as e:
        log.warning(f"Betfair login failed, skipping odds enrichment: {e}")
        return runners

    try:
        live_data = client.get_live_odds_for_date(target_date)
    except Exception as e:
        log.warning(f"Failed to fetch Betfair odds: {e}")
        client.logout()
        return runners
    finally:
        client.logout()

    if not live_data:
        log.info("No Betfair market data returned")
        return runners

    log.info(f"  Fetched {len(live_data)} Betfair runner prices")

    # Build Betfair lookup: (venue_lower, horse_name_lower) -> odds data
    bf_lookup = {}
    for row in live_data:
        venue = (row.get("venue") or "").strip().lower()
        name = (row.get("runner_name") or "").strip()
        # Strip country suffix for matching
        name_clean = re.sub(r"\s*\([A-Z]{2,3}\)\s*$", "", name).strip().lower()
        key = (venue, name_clean)
        bf_lookup[key] = row

    # Match and merge
    runners = runners.copy()
    runners["betfair_back"] = np.nan
    runners["betfair_lay"] = np.nan
    runners["betfair_sp_near"] = np.nan
    runners["betfair_last_traded"] = np.nan
    runners["betfair_market_id"] = ""

    matched = 0
    for idx, runner in runners.iterrows():
        track = str(runner.get("track", "")).strip().lower()
        horse = str(runner.get("horse_name", "")).strip().lower()
        horse_clean = re.sub(r"\s*\([a-z]{2,3}\)\s*$", "", horse).strip()

        # Try direct match
        bf = bf_lookup.get((track, horse_clean))

        # Try partial venue match if direct fails
        if bf is None:
            for (venue, name), data in bf_lookup.items():
                if name == horse_clean and (venue in track or track in venue):
                    bf = data
                    break

        if bf is not None:
            runners.at[idx, "betfair_back"] = bf.get("best_back_price")
            runners.at[idx, "betfair_lay"] = bf.get("best_lay_price")
            runners.at[idx, "betfair_sp_near"] = bf.get("sp_near_price")
            runners.at[idx, "betfair_last_traded"] = bf.get("last_traded_price")
            runners.at[idx, "betfair_market_id"] = bf.get("market_id", "")
            matched += 1

    log.info(f"  Matched {matched}/{len(runners)} runners to Betfair odds")

    # If BFSP column is missing/empty, use best back price as proxy
    if "bfsp" not in runners.columns:
        runners["bfsp"] = np.nan
    mask = runners["bfsp"].isna() & runners["betfair_back"].notna()
    if mask.any():
        runners.loc[mask, "bfsp"] = runners.loc[mask, "betfair_back"]
        log.info(
            f"  Filled {mask.sum()} missing BFSP values with Betfair back prices"
        )

    return runners


# ------------------------------------------------------------------
# Step 4: Run predictions
# ------------------------------------------------------------------

def run_predictions(
    features_df: pd.DataFrame, feature_cols: list[str], model_dir: str
) -> pd.DataFrame:
    """Load the trained model and generate predictions.

    Returns DataFrame with predicted probabilities and BFSP.
    """
    # Load trained model
    model_path = os.path.join(model_dir, "probability_model.lgb")
    meta_path = os.path.join(model_dir, "probability_model_meta.json")

    if not os.path.exists(model_path):
        log.error(f"Trained model not found at {model_path}")
        log.error("Run 'python -m model.trainer' first to train a model.")
        sys.exit(1)

    log.info("Loading trained model...")
    model = FundamentalModel.load(model_dir)

    # Use model's own feature columns if available (ensures consistency)
    if model.feature_cols:
        model_features = model.feature_cols
    else:
        model_features = feature_cols

    # Ensure all model features exist in the data, fill missing with NaN
    for col in model_features:
        if col not in features_df.columns:
            features_df[col] = np.nan

    log.info(f"Running predictions on {len(features_df)} runners...")
    predictions = model.predict(
        features_df, raceid_col="raceid", normalise=True
    )

    # Load blend config and apply blending
    blend_path = os.path.join(model_dir, "blend_config.json")
    if os.path.exists(blend_path):
        with open(blend_path) as f:
            blend_config = json.load(f)
        optimal_lambda = blend_config.get("optimal_lambda", 0.80)
    else:
        optimal_lambda = 0.80

    # For pre-race predictions, we typically don't have actual BFSP yet.
    # If early market prices are available (from morning odds), use them.
    blender = BenterBlender()
    if "bfsp" in predictions.columns and predictions["bfsp"].notna().any():
        log.info(
            f"Blending with market prices (lambda={optimal_lambda})..."
        )
        predictions = blender.blend(
            predictions, lambda_=optimal_lambda
        )
    else:
        # No market prices - use pure model predictions
        log.info("No market prices available - using pure model predictions")
        predictions["p_combined"] = predictions["p_model"]
        predictions["model_fair_bfsp"] = predictions["predicted_bfsp"]
        predictions["edge"] = 0.0
        predictions["edge_pct"] = 0.0

    return predictions


# ------------------------------------------------------------------
# Step 5: Email predictions
# ------------------------------------------------------------------

def format_predictions_text(predictions: pd.DataFrame, target_date: date) -> str:
    """Format predictions into a readable plain-text report."""
    lines = []
    lines.append(f"DAILY RACING PREDICTIONS - {target_date.strftime('%A %d %B %Y')}")
    lines.append("=" * 70)
    lines.append("")

    if len(predictions) == 0:
        lines.append("No runners found for today.")
        return "\n".join(lines)

    # Group by race
    if "raceid" in predictions.columns:
        group_col = "raceid"
    elif "track" in predictions.columns and "race_time" in predictions.columns:
        predictions = predictions.copy()
        predictions["_group"] = (
            predictions["track"].astype(str) + " "
            + predictions["race_time"].astype(str)
        )
        group_col = "_group"
    else:
        group_col = None

    total_runners = len(predictions)
    n_races = (
        predictions[group_col].nunique() if group_col else 1
    )
    lines.append(f"Total: {total_runners} runners across {n_races} races")
    lines.append("")

    if group_col:
        for race_id, race_df in predictions.groupby(group_col):
            race_df = race_df.sort_values("p_model", ascending=False)

            track = race_df["track"].iloc[0] if "track" in race_df.columns else "?"
            rtime = race_df["race_time"].iloc[0] if "race_time" in race_df.columns else "?"
            n_run = len(race_df)

            lines.append(f"  {track} - {rtime} ({n_run} runners)")
            lines.append("  " + "-" * 66)
            has_bf = "betfair_back" in race_df.columns and race_df["betfair_back"].notna().any()
            if has_bf:
                lines.append(
                    f"  {'Rank':<5} {'Horse':<25} {'P(Win)':<8} "
                    f"{'Pred BFSP':<10} {'Fair BFSP':<10} {'BF Back':<9}"
                )
            else:
                lines.append(
                    f"  {'Rank':<5} {'Horse':<25} {'P(Win)':<8} "
                    f"{'Pred BFSP':<10} {'Fair BFSP':<10}"
                )
            lines.append("  " + "-" * 66)

            for rank, (_, row) in enumerate(race_df.iterrows(), 1):
                horse = str(row.get("horse_name", "?"))[:24]
                p_win = row.get("p_model", 0)
                pred_bfsp = row.get("predicted_bfsp", 0)
                fair_bfsp = row.get("model_fair_bfsp", pred_bfsp)

                line = (
                    f"  {rank:<5} {horse:<25} {p_win:<8.1%} "
                    f"{pred_bfsp:<10.1f} {fair_bfsp:<10.1f}"
                )
                if has_bf:
                    bf_back = row.get("betfair_back")
                    bf_s = f"{bf_back:.2f}" if pd.notna(bf_back) else "-"
                    line += f" {bf_s:<9}"
                lines.append(line)
            lines.append("")
    else:
        predictions = predictions.sort_values("p_model", ascending=False)
        for rank, (_, row) in enumerate(predictions.iterrows(), 1):
            horse = str(row.get("horse_name", "?"))[:24]
            p_win = row.get("p_model", 0)
            pred_bfsp = row.get("predicted_bfsp", 0)
            lines.append(f"  {rank}. {horse} - P(Win): {p_win:.1%}, "
                         f"Predicted BFSP: {pred_bfsp:.1f}")

    # Top picks summary
    lines.append("")
    lines.append("TOP PICKS (Highest P(Win) per race)")
    lines.append("=" * 70)

    if group_col:
        for race_id, race_df in predictions.groupby(group_col):
            top = race_df.sort_values("p_model", ascending=False).iloc[0]
            track = top.get("track", "?")
            rtime = top.get("race_time", "?")
            horse = top.get("horse_name", "?")
            p_win = top.get("p_model", 0)
            pred_bfsp = top.get("predicted_bfsp", 0)
            lines.append(
                f"  {track} {rtime}: {horse} "
                f"(P={p_win:.1%}, BFSP={pred_bfsp:.1f})"
            )

    # Value bets (if edge data available)
    if "edge" in predictions.columns:
        value_bets = predictions[predictions["edge"] > 0.05].sort_values(
            "edge", ascending=False
        )
        if len(value_bets) > 0:
            lines.append("")
            lines.append("VALUE BETS (Edge > 5%)")
            lines.append("=" * 70)
            for _, row in value_bets.iterrows():
                horse = row.get("horse_name", "?")
                track = row.get("track", "?")
                rtime = row.get("race_time", "?")
                edge = row.get("edge_pct", 0)
                lines.append(
                    f"  {track} {rtime}: {horse} (Edge: {edge:.1f}%)"
                )

    lines.append("")
    lines.append("-" * 70)
    lines.append("Generated by Ultra Betting prediction pipeline")
    lines.append(f"Model: {MODEL_DIR}")
    lines.append(
        "Disclaimer: Predictions are for informational purposes only. "
        "Bet responsibly."
    )

    return "\n".join(lines)


def format_predictions_html(predictions: pd.DataFrame, target_date: date) -> str:
    """Format predictions as an HTML email body."""
    html = []
    html.append("<html><body>")
    html.append(
        f"<h2>Daily Racing Predictions - "
        f"{target_date.strftime('%A %d %B %Y')}</h2>"
    )

    if len(predictions) == 0:
        html.append("<p>No runners found for today.</p>")
        html.append("</body></html>")
        return "\n".join(html)

    # Determine grouping column
    if "raceid" in predictions.columns:
        group_col = "raceid"
    elif "track" in predictions.columns and "race_time" in predictions.columns:
        predictions = predictions.copy()
        predictions["_group"] = (
            predictions["track"].astype(str) + " "
            + predictions["race_time"].astype(str)
        )
        group_col = "_group"
    else:
        group_col = None

    total_runners = len(predictions)
    n_races = predictions[group_col].nunique() if group_col else 1
    html.append(
        f"<p><strong>{total_runners} runners</strong> across "
        f"<strong>{n_races} races</strong></p>"
    )

    # Top picks summary table
    html.append("<h3>Top Picks (Highest P(Win) per race)</h3>")
    html.append(
        "<table border='1' cellpadding='6' cellspacing='0' "
        "style='border-collapse:collapse; font-family:monospace;'>"
    )
    html.append(
        "<tr style='background:#333; color:white;'>"
        "<th>Track</th><th>Time</th><th>Horse</th>"
        "<th>P(Win)</th><th>Pred BFSP</th></tr>"
    )

    if group_col:
        for race_id, race_df in predictions.groupby(group_col):
            top = race_df.sort_values("p_model", ascending=False).iloc[0]
            track = top.get("track", "?")
            rtime = top.get("race_time", "?")
            horse = top.get("horse_name", "?")
            p_win = top.get("p_model", 0)
            pred_bfsp = top.get("predicted_bfsp", 0)
            html.append(
                f"<tr><td>{track}</td><td>{rtime}</td>"
                f"<td><strong>{horse}</strong></td>"
                f"<td>{p_win:.1%}</td><td>{pred_bfsp:.1f}</td></tr>"
            )
    html.append("</table>")

    # Full race-by-race breakdown
    html.append("<h3>Full Race Breakdown</h3>")

    if group_col:
        for race_id, race_df in predictions.groupby(group_col):
            race_df = race_df.sort_values("p_model", ascending=False)
            track = race_df["track"].iloc[0] if "track" in race_df.columns else "?"
            rtime = race_df["race_time"].iloc[0] if "race_time" in race_df.columns else "?"

            html.append(
                f"<h4>{track} - {rtime} ({len(race_df)} runners)</h4>"
            )
            html.append(
                "<table border='1' cellpadding='4' cellspacing='0' "
                "style='border-collapse:collapse; font-size:13px;'>"
            )
            has_bf = "betfair_back" in race_df.columns and race_df["betfair_back"].notna().any()
            bf_header = "<th>BF Back</th><th>BF Lay</th>" if has_bf else ""
            html.append(
                "<tr style='background:#eee;'>"
                "<th>#</th><th>Horse</th><th>P(Win)</th>"
                f"<th>Predicted BFSP</th><th>Fair BFSP</th>{bf_header}</tr>"
            )

            for rank, (_, row) in enumerate(race_df.iterrows(), 1):
                horse = row.get("horse_name", "?")
                p_win = row.get("p_model", 0)
                pred_bfsp = row.get("predicted_bfsp", 0)
                fair_bfsp = row.get("model_fair_bfsp", pred_bfsp)
                bg = "#ffffcc" if rank == 1 else ""
                style = f" style='background:{bg}'" if bg else ""
                bf_cells = ""
                if has_bf:
                    bf_back = row.get("betfair_back")
                    bf_lay = row.get("betfair_lay")
                    bf_back_s = f"{bf_back:.2f}" if pd.notna(bf_back) else "-"
                    bf_lay_s = f"{bf_lay:.2f}" if pd.notna(bf_lay) else "-"
                    bf_cells = f"<td>{bf_back_s}</td><td>{bf_lay_s}</td>"
                html.append(
                    f"<tr{style}><td>{rank}</td>"
                    f"<td>{horse}</td>"
                    f"<td>{p_win:.1%}</td>"
                    f"<td>{pred_bfsp:.1f}</td>"
                    f"<td>{fair_bfsp:.1f}</td>{bf_cells}</tr>"
                )
            html.append("</table>")

    # Value bets
    if "edge" in predictions.columns:
        value_bets = predictions[predictions["edge"] > 0.05].sort_values(
            "edge", ascending=False
        )
        if len(value_bets) > 0:
            html.append("<h3>Value Bets (Edge &gt; 5%)</h3>")
            html.append(
                "<table border='1' cellpadding='4' cellspacing='0' "
                "style='border-collapse:collapse;'>"
            )
            html.append(
                "<tr style='background:#4CAF50; color:white;'>"
                "<th>Track</th><th>Time</th><th>Horse</th>"
                "<th>Edge</th></tr>"
            )
            for _, row in value_bets.iterrows():
                html.append(
                    f"<tr><td>{row.get('track', '?')}</td>"
                    f"<td>{row.get('race_time', '?')}</td>"
                    f"<td>{row.get('horse_name', '?')}</td>"
                    f"<td>{row.get('edge_pct', 0):.1f}%</td></tr>"
                )
            html.append("</table>")

    html.append("<hr>")
    html.append(
        "<p style='font-size:11px; color:#888;'>"
        "Generated by Ultra Betting prediction pipeline. "
        "Predictions are for informational purposes only. "
        "Bet responsibly.</p>"
    )
    html.append("</body></html>")

    return "\n".join(html)


def send_email(
    recipient: str,
    subject: str,
    text_body: str,
    html_body: str,
) -> bool:
    """Send predictions email via SMTP.

    Uses environment variables for SMTP configuration:
        SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD
    """
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USERNAME")
    smtp_pass = os.getenv("SMTP_PASSWORD")

    if not smtp_user or not smtp_pass:
        log.error(
            "SMTP_USERNAME and SMTP_PASSWORD environment variables must be set "
            "to send email. Add them to your .env file."
        )
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = recipient

    msg.attach(MIMEText(text_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipient, msg.as_string())
        log.info(f"Email sent to {recipient}")
        return True
    except Exception as e:
        log.error(f"Failed to send email: {e}")
        return False


# ------------------------------------------------------------------
# Main Pipeline
# ------------------------------------------------------------------

def run_pipeline(
    target_date: date,
    db_path: str = DB_PATH,
    model_dir: str = MODEL_DIR,
    recipient: str = RECIPIENT_EMAIL,
    dry_run: bool = False,
) -> pd.DataFrame:
    """Execute the full daily predictions pipeline.

    1. Pull today's racecards from horseracebase.com
    2. Download and store racecard CSV
    3. Look up runners and generate historic performance data
    4. Run through predictions model to predict BFSP
    5. Send predictions via email

    Args:
        target_date: The date to predict for.
        db_path: Path to the historical SQLite database.
        model_dir: Directory containing trained model artifacts.
        recipient: Email address to send predictions to.
        dry_run: If True, print predictions but don't send email.

    Returns:
        DataFrame of predictions.
    """
    log.info(f"{'='*60}")
    log.info(f"DAILY PREDICTIONS PIPELINE - {target_date}")
    log.info(f"{'='*60}")

    # Step 1 & 2: Pull racecards
    log.info("Step 1: Logging in to horseracebase.com...")
    session = create_session()
    user_id = login(session)
    if not user_id:
        log.error("Failed to login. Check HRB_USERNAME and HRB_PASSWORD.")
        sys.exit(1)

    log.info("Step 2: Downloading today's racecard...")
    today_runners = get_todays_runners(session, user_id, target_date)

    if len(today_runners) == 0:
        log.warning(f"No runners found for {target_date}. No racing today?")
        return pd.DataFrame()

    log.info(
        f"  Found {len(today_runners)} runners for {target_date}"
    )

    # Step 3: Generate historic features
    log.info("Step 3: Loading historical data and building features...")
    historical = load_historical_data(db_path)

    # Step 3b: Enrich with live Betfair exchange odds
    log.info("Step 3b: Fetching live Betfair exchange odds...")
    today_runners = enrich_with_betfair_odds(today_runners, target_date)

    features_df, feature_cols = build_features_for_runners(
        today_runners, historical, target_date
    )
    log.info(f"  Built features for {len(features_df)} runners")

    # Step 4: Run predictions
    log.info("Step 4: Running predictions...")
    predictions = run_predictions(features_df, feature_cols, model_dir)
    log.info(f"  Generated predictions for {len(predictions)} runners")

    # Step 5: Email results
    subject = (
        f"Racing Predictions - "
        f"{target_date.strftime('%A %d %b %Y')}"
    )
    text_body = format_predictions_text(predictions, target_date)
    html_body = format_predictions_html(predictions, target_date)

    if dry_run:
        log.info("DRY RUN - printing predictions to stdout:")
        print("\n" + text_body)
    else:
        log.info(f"Step 5: Sending predictions to {recipient}...")
        sent = send_email(recipient, subject, text_body, html_body)
        if sent:
            log.info("Pipeline complete - email sent successfully!")
        else:
            log.warning(
                "Pipeline complete but email failed. "
                "Printing predictions to stdout:"
            )
            print("\n" + text_body)

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Daily racing predictions pipeline"
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Target date (YYYY-MM-DD). Default: today",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=DB_PATH,
        help=f"Path to SQLite database (default: {DB_PATH})",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=MODEL_DIR,
        help=f"Path to model artifacts (default: {MODEL_DIR})",
    )
    parser.add_argument(
        "--email",
        type=str,
        default=RECIPIENT_EMAIL,
        help=f"Recipient email (default: {RECIPIENT_EMAIL})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print predictions to stdout instead of sending email",
    )
    args = parser.parse_args()

    target_date = (
        date.fromisoformat(args.date) if args.date else date.today()
    )

    run_pipeline(
        target_date=target_date,
        db_path=args.db,
        model_dir=args.model_dir,
        recipient=args.email,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
