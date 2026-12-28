"""The trading settings.

A setting comes from trading/config.json (the paper forward test) or trading/config_live.json (the owner's
live book), then from an environment variable TRADING_<NAME> (so a repository variable can change it without a
commit), then from the command line. The paper trader simulates orders against Betfair's live prices and places
none; the live trader (auto_trade.py --live, and only with TRADING_LIVE=yes) places them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

STRATEGIES = ("rule", "value", "owner", "race_kelly", "closing_clv")
STAKINGS = ("level", "to_win", "kelly")


@dataclass
class Limits:
    bank: float = 1000.0                 # the bank the Kelly fractions and limits are sized on, £
    max_stake: float = 25.0              # one bet, £
    max_race_stake: float = 75.0         # all bets on one race, £
    max_daily_turnover: float = 1000.0   # everything staked today, £
    max_bets_per_day: int = 150
    daily_stop_loss: float = 150.0       # stop betting once today's settled loss reaches this, £
    min_stake: float = 2.0               # Betfair's smallest back stake, £
    min_price: float = 1.5
    max_price: float = 30.0
    min_market_matched: float = 500.0    # the market's matched volume before we trade, £
    min_runner_matched: float = 100.0    # closing_clv: the runner's matched money before we back it (when reported), £
    min_bsp_liability: float = 10.0      # the smallest lay at BSP sent; a smaller trade-out waits for more fills, £
    liquidity_share: float = 0.5         # of the size offered at the best back price


@dataclass
class TradingConfig:
    strategy: str = "rule"               # rule | value | owner | race_kelly | closing_clv
    staking: str = "level"               # level | to_win | kelly (race_kelly: Kelly; closing_clv: to win before commission)
    unit: float = 5.0                    # level stake, £
    target: float = 10.0                 # stake to win this much after commission, £
    kelly_fraction: float = 0.25
    model_weight: float = 0.5            # the model's weight in the pooled price (trading/pricing.py)
    margin: float = 0.2                  # rule: back where ln(best back / model price) >= margin
    min_edge: float = 0.02               # value, owner: expected profit per unit on the pooled price
    underlay: float = 0.10               # owner: back the favourite down to this far under fair
    clv_bar: float = 0.03                # closing_clv: back where the expected CLV at the best back is at least this
    closing_model: str = "data/models/closing_model.json"              # closing_clv: the closing model
    closing_model_novol: str = "data/models/closing_model_novol.json"  # ... for a race whose feed has no volume
    closing_volume: bool = True          # closing_clv: read each runner's matched money where the feed carries it (the
                                         # volume model, the GBP100 floor); False reads every race as the delayed feed
    closing_spread: str | None = None    # closing_clv: the spread-aware forecast's file (data/models/closing_spread.json)
                                         # in place of the no-volume closing model; None: the closing model as ever
    topups: bool = True                  # closing_clv: top a horse up to its target; False backs each horse once
    stake_floor: float = 0.0             # closing_clv: the least a horse is staked, whatever its price (0: none), £
    topup_to: str = "winnings"           # closing_clv top-ups: winnings (to win cfg.target at the prices matched) or
                                         # stake (to the stake that wins cfg.target at the price now, floor and cap kept)
    min_move: float = -100.0             # closing_clv: back only where ln(best back / predicted BFSP) is at least this:
                                         # 0 never backs under the model's own price (the owner, 20 Oct); -100 is off
    max_topups: int | None = None        # closing_clv: at most this many top-ups a horse (a first back and this many more
                                         # matched backs; the owner, 21 Oct: 5); None: no cap
    ladder: bool = False                 # closing_clv: each back's limit at the lowest of the best backs still at the bar
                                         # (expected CLV at its own price) and the guard (min_move), so one order takes
                                         # the levels below the best back too (the owner, 20 Oct); False: the best back
    topup_pretake: bool = False          # closing_clv top-ups: judged on the expected CLV of the book as read before our
                                         # own latest fill on the horse, until that book has moved by more than our take
                                         # (audit MC-1 / EL-04 / DP4: a top-up read our own take from the best back as
                                         # the market shortening); False: the book as read now (the rule to 30 Nov 2026)
    topup_clv_bar: float | None = None   # closing_clv: the expected-CLV bar of a top-up and of its ladder levels; None:
                                         # clv_bar. It can only raise the bar: the plan is made at clv_bar
    target_by_hours: list | None = None  # closing_clv: the to-win target by hours to the off, [[hours, target], ...]: the
                                         # target of the first pair, from the most hours down, whose hours the time to
                                         # the off reaches (e.g. [[6, 800], [3, 400], [0, 200]]); none reached: target.
                                         # The floor, the cap and the day's limit as ever; None: target at every hour
    clv_draws: int = 20000               # closing_clv: draws of the BSP book per race
    commission: float = 0.05
    trade_from: str = "08:00"            # UK time: the tested edge is on the morning price
    trade_until: str = "11:00"
    stop_before_off: int = 5             # minutes: no new bets closer to the off than this
    trade_out: bool = True               # close each position with a lay at BSP: take the price's move, not the result
    trade_out_at: str = "fill"           # fill: lay at BSP as soon as the back matches; before_off: just before the off
    trade_out_before_off: int = 3        # minutes before the off, for before_off
    poll_seconds: int = 60
    countries: tuple = ("GB", "IE")
    limits: Limits = field(default_factory=Limits)

    def validate(self) -> "TradingConfig":
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy {self.strategy!r}: one of {STRATEGIES}")
        if self.staking not in STAKINGS:
            raise ValueError(f"staking {self.staking!r}: one of {STAKINGS}")
        if self.topup_to not in ("winnings", "stake"):
            raise ValueError("topup_to: winnings or stake")
        if self.stake_floor < 0:
            raise ValueError("stake_floor is at least 0")
        if self.max_topups is not None and int(self.max_topups) < 0:
            raise ValueError("max_topups is at least 0, or null for no cap")
        if self.topup_clv_bar is not None:
            self.topup_clv_bar = float(self.topup_clv_bar)
        if self.target_by_hours is not None:
            try:
                pairs = [[float(h), float(t)] for h, t in self.target_by_hours]
            except (TypeError, ValueError):
                raise ValueError("target_by_hours: [[hours, target], ...] or null") from None
            if not pairs or any(not (h >= 0) or not (t > 0) for h, t in pairs):
                raise ValueError("target_by_hours: at least one pair, hours at least 0 and a target over 0")
            self.target_by_hours = sorted(pairs, key=lambda p: -p[0])
        if self.trade_out_at not in ("fill", "before_off"):
            raise ValueError("trade_out_at: fill or before_off")
        if not 0 < self.kelly_fraction <= 1:
            raise ValueError("kelly_fraction lies in (0, 1]")
        if not 0 <= self.model_weight <= 1:
            raise ValueError("model_weight lies in [0, 1]")
        if self.limits.max_stake > self.limits.max_race_stake or self.limits.min_stake > self.limits.max_stake:
            raise ValueError("limits: min_stake <= max_stake <= max_race_stake")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


#: settings whose default is None, read from a TRADING_* variable by their own parser (a list as JSON)
_PARSE = {"topup_clv_bar": float, "closing_spread": str, "target_by_hours": json.loads}


def _coerce(value: str, like):
    if isinstance(like, bool):
        return str(value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int):
        return int(value)
    if isinstance(like, float):
        return float(value)
    if isinstance(like, tuple):
        return tuple(v.strip() for v in str(value).split(",") if v.strip())
    return str(value)


def load_config(path: str | None = None, env: dict | None = None, overrides: dict | None = None) -> TradingConfig:
    """The settings: defaults, then the JSON file, then TRADING_* variables, then overrides."""
    env = os.environ if env is None else env
    raw: dict = {}
    if path and Path(path).exists():
        raw = json.loads(Path(path).read_text())
    limits = Limits(**raw.pop("limits", {}))
    cfg = TradingConfig(**{k: (tuple(v) if k == "countries" else v) for k, v in raw.items()}, limits=limits)
    for f in fields(TradingConfig):
        if f.name == "limits":
            continue
        key = f"TRADING_{f.name.upper()}"
        if env.get(key, "") != "":
            parse = _PARSE.get(f.name)
            setattr(cfg, f.name, parse(env[key]) if parse else _coerce(env[key], getattr(cfg, f.name)))
    for f in fields(Limits):
        key = f"TRADING_{f.name.upper()}"
        if env.get(key, "") != "":
            setattr(cfg.limits, f.name, _coerce(env[key], getattr(cfg.limits, f.name)))
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        target = cfg.limits if hasattr(cfg.limits, k) and not hasattr(cfg, k) else cfg
        setattr(target, k, v)
    return cfg.validate()
