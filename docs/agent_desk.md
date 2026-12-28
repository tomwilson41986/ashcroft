# racing² agent desk

An autonomous, self-improving trading team across horse racing, greyhounds, football, tennis and cricket on Betfair.
Several validated strategies may run at once on one market. The team reviews its own results and improves.

## The owner's decisions, 10 Nov 2026

1. **Fully autonomous.** Agents promote and scale strategies inside one global bankroll and day loss the owner sets.
   The owner reviews after the fact.
2. **The 9 Nov freeze is lifted for the agents.** Every test is still written in `reports/research_ledger.jsonl`
   before its run and read against the deflated Sharpe (`research/overfit.py`, at least 0.95, every trial counted).
3. **Agents run as Claude Code scheduled tasks.** No API bill. The order path stays deterministic Python.

## Where we start

| Sport | State | Source |
|---|---|---|
| Horse racing | One validated edge: the morning back closed at the SP, +3.54% net CLV (90% +2.86% to +4.19%) on 12,389 out-of-sample trades | `reports/preregistration_clv_oos.md:32` |
| Horse racing | Leads only: lays as a second book +GBP827 over 21 days (0.44% of liability); a late-price model near the off +2.9% CLV on 4.8 bets a day | `TRADING.md:1787-1790,1814-1820` |
| Greyhounds | "The core hypothesis is falsified"; over 20,000 rules, none passed; paper twice flattered by the fill model | `reports/greyhound_audit_1105.md:10-21` |
| Football | "No strategy is profitable yet" | `reports/football_model_rethink.md:678` |
| Tennis | Match data only; no tennis price of any kind held | `reports/open_close/data.md:213` |
| Cricket | Census only: match odds a median GBP1.67m a day; no price history, no model | `reports/open_close/markets.md:30-31` |

## Design

```
 LLM agents (scheduled Claude Code sessions: git and a results branch only; no Betfair key, no AWS write)
   Researcher (one a sport)                 Analyst (nightly; weekly report)
      | PR: strategy code + registry entry + ledger line     | findings and new ideas -> desk/backlog/<sport>.jsonl
      v                                                      v
 ------ the repository is the team's memory: desk/strategies/  research_ledger.jsonl  desk/backlog/  playbook ------
      | CI (desk-ci.yml, deterministic): tests, workflow guards, registry, ledger append-only, gate hashes
      v                    deterministic Python on the UK runners
   Gatekeeper: promote / scale / demote by pre-registered arithmetic
   Strategy -> Intent -> desk/risk.py -> exchange          desk/warden.py: the account against the envelope -> STOP
                          ^ the envelope: DESK_* repository variables (the owner's alone)
```

Principles:

1. **An LLM never places, sizes or promotes.** Agents write hypotheses and code. Strategies emit intents. Only
   `desk/risk.py` turns an intent into an order. Only the gatekeeper changes a stage or a stake.
2. **The envelope is out of the agents' reach.** It lives in repository variables. Unset or malformed means paper.
3. **Real fills are the truth test.** Scaling reads Betfair's cleared orders by strategy reference, never a
   strategy's own ledger or a paper fill model.
4. **Forward days only.** A backtest earns paper and nothing more; a gate reads days after its registration. The gate
   is hash-pinned when registered; an amendment is a new strategy.
5. **The live horse trader is not refactored.** New strategies run in their own processes under their own reference
   prefix; the horse trader adopts only `ash...` orders (`trading/session.py:634-637`).

## Strategy lifecycle

| Stage | Money | Moves up when |
|---|---|---|
| research | none | ledger line and registry entry merged before the run; walk-forward at real book prices; interval above zero; deflated Sharpe at least 0.95 with every trial in the sport counted |
| paper | none | the registered number of forward days (at least 30, `research/overfit.py MIN_OBS`), read once, the same test |
| pilot | the pilot budget in the envelope | live fills and CLV inside the tolerance set from paper; no reconciliation break |
| scaled | one stake step at a time | the realised live interval above zero at the current step; the next step fits the envelope |

Down moves are automatic: a strategy's day loss halts its day; pilot CLV below paper by the tolerance demotes it and
marks that fill model invalid; repeated demotion retires it. Step sizes derive from the envelope; no figure is set here.

## Several strategies on one market

Each strategy has its own prefix and process. `desk/risk.py` sees every desk strategy's positions on the market, so
a second book near the off knows what the morning book already holds; it caps the market's worst case for the
strategy and for the desk together. Horse racing's first candidates are in `desk/backlog/horse_racing.jsonl`:
the late book, the lay book, a subset book, the stake floor at long prices; resting orders wait for the horse stream.

## The agents

| Role | Cadence | Does |
|---|---|---|
| Researcher (one a sport) | daily | top backlog item -> ledger line and registry entry (with its stated chance of passing) -> code -> queue the run -> read the result -> record it |
| Analyst | nightly; weekly report | per strategy: Betfair's record against the ledger, CLV, slippage, live against paper; new ideas to the backlog; past ideas scored against their stated chances; the playbook updated with what failed and why; the owner's racing² report |

Review is deterministic CI, not a second agent's approval: one bot identity cannot approve itself.

## Phases

| Phase | What | Who |
|---|---|---|
| 0a Lock-down | The checklist below | The owner |
| 0b Control layer | `desk/` registry, envelope, risk kernel, accounting, warden (alert only), ledger checks, CI | This change |
| Now, in parallel | Tennis and cricket prices recorded (forward gates need 30 periods); the BASIC Historic Data plans for both | The owner, then the data jobs |
| 1 | Horse multi-strategy: strategy interface, desk exchange (limit lays, cancel by reference), replay on recorded books; the late, lay and subset books in replay then paper | Build |
| 2 | Gatekeeper and the agent loop on horses: results queue, two scheduled tasks, the warden with `--enforce` | Build, then the owner switches |
| 3 | Greyhounds and football: the registered trials become registry entries; execution-led ideas only | Agents |
| 4 | Tennis and cricket models once a season of prices is held | Agents |

## Phase 1 so far (11 Nov 2026)

- `desk/strategy.py`: a strategy is a pure function from a `MarketView` (the market, its book, each runner, the
  closing model's view on demand) to `Intent`s; `on_fill` tells it what matched.
- `desk/session.py` `DeskSession`: several strategies on one market, every intent through the kernel in paper mode,
  each order under the strategy's own reference (`<prefix><mmdd>-...`), settled at the BSP from Betfair's record.
  It runs on the replay's shared book beside the live rule (`research/arms/core.py run_agents`). Paper only.
- `desk/algos/lay_book.py`: the lay arm ported as the desk's first strategy, registered at the research stage
  (`desk/strategies/horse_racing/horse-lay-book.json`, gate pinned) and in the ledger (`desk-lay-book-1111`).
  On the arms' test day it reproduces the arm's fills and score exactly (`tests/test_desk_session.py`).
- The first replay (`research/queries/done/desk_lay_book_1111.py`, run 42972505001) was **not read**: the port's
  fills differed from the arm's on all 29 days. Cause: the port sized every lay at the start of the minute against
  the same day-liability room, where the arm sizes each as it sends it; and its check compared the port under the
  registered limits with an arm that has none. Fixed with `Strategy.revise` (each order sized as it is sent) and a
  test of the case; the ledger holds the result line.
- The second replay (`research/queries/done/desk_lay_book_1112.py`, run 42988481613) was **not read** either: the port
  matched the arm exactly on 14 of 29 days and by a penny on most of the rest. Cause: the kernel's pence floor lost a
  penny on some exact stakes in floating point (1.13 became 1.12). Fixed and tested. Under the registered limits the
  0.2 price collar was the only limit that bound (38 refusals, all on the walk up the lay ladder).
- `research/queries/desk_lay_book_1113.py` (ledger `desk-lay-book-1113`, registered before the run): 1112's design
  and reading unchanged. If its parity fails again, the work stops for a report rather than a fourth fix.
- Not yet: a live desk exchange (phase 2, behind the pilot stage); the late and subset books (they need a model fitted
  on late prices and a new book construction first: `desk/backlog/horse_racing.jsonl`).

## 0a Lock-down: the owner's checklist before anything autonomous bets

Found in review, 10 Nov 2026; every item gone through again on 26 Dec 2026 against the workflow files and what GitHub's
API answers. **No agent may bet yet: six of the nine are open, and none of the six can be closed from the code.** The
lay book bets from 27 Dec 2026 on the owner's own word (ledger `lay-book-live-1226`), not on this list.

Done, 26 Dec 2026 change (the owner: "fix all the findings and implement recommendations"):

- [x] **The horse kill switch failed open.** `auto_trade.KillSwitch`: `trading/STOP` not read for three minutes, or not
      once yet, holds new backs and top-ups until S3 answers; the lays at the SP and the settling go on. Check:
      `tests/test_live_trading.py test_no_bet_goes_on_until_the_kill_switch_has_been_read_once`,
      `test_a_switch_unread_for_three_minutes_holds_new_bets_only_and_the_day_goes_on`.
- [x] **The morning kill switch failed open.** `morning/live.py`: no new order while S3 will not say whether a STOP
      object is there; asked again each minute to 10:15 UK. Check: `tests/test_morning_live.py
      test_no_new_order_while_s3_will_not_say_and_the_lays_go_on`. The lay book's own fails safe since its first day
      (`laybook/live.py` STOP_KEYS; `tests/test_laybook.py`).

Open, the owner's alone (GitHub's settings, AWS):

- [ ] **Branch workflows hold secrets.** A push to `claude/happy-ritchie-*` runs that branch's own workflow files, and a
      workflow file may ask for any secret of the repository, the live key among them: whoever can push there has them
      all. As written on 26 Dec 2026 those that run on such a push take: the Betfair login, the AWS key and the e-mail
      login (`live-odds.yml`); the AWS key (`research-query.yml`, `research-lab.yml`, `research-loop.yml`,
      `residual-screen.yml`, `shadow-candidate.yml`); the horseracebase login (`hrb-card-probe.yml`). No workflow names a
      GitHub Environment. In this order, never on a race morning: (1) *owner:* Settings > Environments, one named
      `live`, limited to the default branch, holding copies of the Betfair, e-mail and AWS secrets; (2) *the code:*
      `environment: live` on each job that uses them; (3) *owner:* those secrets taken off the repository. Step 3 before
      step 2 would leave the trader with no login.
- [ ] **A research query holds the AWS key** (`research-query.yml`, "Run the queries"), the one that writes and deletes
      STOP objects (`greyhound-stop.yml`). *Owner:* an AWS user that may only read the bucket and write under the
      research jobs' own folders, its key added as a new pair of repository secrets. *Then the code:* the five research
      workflows above read that pair.
- [ ] **Branch protection.** GitHub's API on 26 Dec 2026: the default branch is not protected and there is no ruleset.
      `desk-ci.yml` runs on every pull request and passes, and `.github/CODEOWNERS` is written; neither is required.
      *Owner:* Settings > Rules, on the default branch: a pull request, the check "check" (Desk checks) and code-owner
      review required. A job that pushes to it itself (`train-bfsp.yml`, `h2h-fetch.yml`) then needs an exception or a pull
      request of its own.
- [ ] **STOP resume behind approval.** `greyhound-stop.yml` still takes `resume` from anyone who can run a workflow.
      *Owner:* an Environment with themselves as required reviewer. *Then the code:* `resume` as its own job in it, with
      `stop` left free.
- [ ] **The envelope:** `DESK_BANKROLL`, `DESK_DAILY_LOSS`, `DESK_SPORT_SHARE`, `DESK_RESERVE`, `DESK_PILOT_BUDGET`,
      `DESK_MAX_MARKET_EXPOSURE` (`desk/envelope.py`; unset means paper, `tests/test_desk.py
      test_no_envelope_means_paper`). *Owner:* the figures, as repository variables; no code sets them. The lay book does
      not read them: its limits are its registry entry and `laybook/config.json`.
- [ ] **The warden's runner.** `desk-warden.yml` has never run: 1,463 of its 1,463 starts to 26 Dec 2026 were skipped, for
      want of `DESK_RUNNER`, so nothing watches the account as a whole. *Owner:* that repository variable, an existing UK
      label that is up, never the horse racing runner (the job refuses that one). It only alerts.
- [x] **The repository is public:** every strategy, gate and ledger line is readable by anyone, and so are its runs'
      logs. Accepted as it is (the owner, 27 Dec 2026: "Leave it public"); the old logs that showed the account's balance
      were deleted that day (ledger `public-logs-1227`), and new text carries changes in the account, never the balance. The code keeps the account's balance out of the live trader's log and
      artifact from the 26 Dec 2026 change (`auto_trade.public`, `tests/test_live_trading.py
      test_the_accounts_amounts_go_to_s3_and_the_email_and_never_to_the_public_log_or_artifact`); what older logs and
      this repository's history already show stays there. While it is public, Settings > Actions > General should ask for
      approval of every outside contributor's run: the runners are the owner's own machines.

Found since, 15 Dec 2026: **live jobs on the wrong machine.** The live runner's label is the generic `self-hosted`, and
the US paper machine answers to it too. A job that lands there stops before anything runs and the trader is asked for
again (`tests/test_workflow_guards.py test_live_runner_jobs_run_only_on_the_uk_server`,
`test_a_session_on_the_wrong_runner_is_asked_for_again_and_nothing_else`); in the 26 Dec 2026 change
`hold-us-paper.yml` keeps that machine busy so that none lands there. The cure is the *owner's,* on the server: that
machine registered again with its own label alone (`docs/RUNNERS.md`).

## What exists in 0b

```bash
python -m desk.registry --list      # the inventory: every trader that can place an order (17 entries, 26 Dec 2026)
python -m desk.registry --check     # ids, prefixes (unique, never ash for a new one), gates, limits
python -m desk.trials --check --base origin/claude/scrape-horse-racing-results-vaHKc
python -m desk.warden --out out/warden.json    # read-only; exit 2 on a breach, 3 on a read error
```

The warden reads only `listCurrentOrders` and `listClearedOrders` (both already used by the live traders, here for
the first time without market ids) and `getAccountFunds`. Betfair's account statement (`getAccountStatement`) is not
read yet: its fields could not be checked against Betfair's documentation on 10 Nov 2026 (the reference pages refused
the fetch), so it waits for phase 2.

## The high-frequency track (the owner, 11 Nov 2026)

"What about if we were to execute hundreds or thousands of trades per market? Both sides of the line. Developing a
model to predict the next price move ... Kalman, Markov chain ... particularly <5 minutes to the off."

What the repo already shows, before any of it is built:
- Quoting both sides around the mid lost in both sports (horses -GBP17,554 over 22 days, research ledger line 590;
  greyhounds every margin, `reports/greyhound_model.md:1230-1236`): resting orders fill when the price runs through them.
- Short-term taker rules lost (greyhound stream lab 0 of 86, `reports/greyhound_edge_search.md:213`; horse small book
  near the off 0 of 54, ledger 663).
- Betfair's transaction charge for high order counts is unverified (`reports/open_close/markets_sources.md:16`): it must
  be read off the account's charges page before any money moves.

Stages, each gated on the last:
1. **Prediction** (`research/micro/`): can the next mid move be predicted from the order book in the last 300 s?
   Baseline, queue-imbalance logistic, Markov chain, Kalman fair price, LightGBM; walk-forward by day; sealed days.
   First test: `research/queries/micro_next_move_1111.py` (ledger `micro-next-move-1111`), greyhounds; horses once 10
   days of horse stream are held (from 12 Nov).
2. **Simulation**: a queue-aware, latency-aware simulator built on `research/greyhound/stream_replay.py`, counting every
   order and cancel; model-skewed market making, one-sided passive, and a taker control; after commission, the Expert
   Fee and the transaction charge.
3. **A penny fill probe** (the owner's approval and budget): the simulator's fills checked against real ones.
4. **Build**: a stream-fed trader with the order stream, batched orders, a dead-man cancel, on a supervised host.

### Results, 11 Nov 2026

- **Lay book, third run** (`desk-lay-book-1113`, research-query 43009125741). The port matches the arm on all 29
  days. Registered verdict: not yet read, because 29 days is under the 30 the deflated Sharpe needs (10 Nov's price
  file was not in yet).
  - Under its registered limits: GBP+1,124.11 over 29 days on GBP107,427 of liability.
  - Mean GBP+38.76 a day (90% +24.46 to +52.73), up on 23 days.
  - It reruns unchanged once the 30th day is in.
- **Lay book, read on 30 days, 12 Nov** (`desk-lay-book-1113`, research-query 43194529542): **does not pass.**
  - The port matched the arm on all 30 days (12 Oct - 10 Nov).
  - Under its registered limits it made GBP+1,243.56 on GBP111,001 of liability: a mean of GBP+41.45 a day (90%
    +27.03 to +55.08), up on 24 of 30 days.
  - The deflated Sharpe was 0.911 with 319 trials counted, below the 0.95 required. The interval alone is not
    enough under the house rule.
  - The lay book stays at research. A further test needs a new registration on forward days only, opened with the
    owner.
- **Lay book, 30-day forward paper test, from 13 Nov** (the owner, 12 Nov: "start the 30-day forward paper test of the
  lay book, with no money at risk"; ledger `desk-lay-book-paper-1112`, registered before its first day; stage
  `paper`).
  - No order and no Betfair call. Each forward day is replayed from the live trader's recorded books through the desk,
    with the registered params and limits, closed at the BSP after the reductions and 2%
    (`research/queries/done/desk_lay_book_paper_1112.py`).
  - The window is the first 30 forward days with data, extended only while the fills are under 300. It stays blind
    until then: the query prints counts only.
  - It is read once against the pinned gate: positive sum, 90% interval above zero, deflated Sharpe >= 0.95 with every
    horse-racing trial counted.
  - A pass makes it a candidate for pilot, the owner's decision after the lock-down and the envelope.
  - Check-ins: a count-only run on 27 Nov; the reading from 14 Dec.
- **Lay book, read on 25 Dec** (`desk-lay-book-paper-1112`, research-query 51848674856): **missed its gate.** 30 unseen
  days, 13 Nov to 12 Dec, on GBP4,000 of liability a day: GBP+50.30 a day (90% +32.93 to +66.43), up on 26 of 30, the
  deflated Sharpe 0.858 with 565 trials against the 0.95 asked (`outputs/strategies_1225/lay_book_forward_1112.txt`).
- **Lay book, live from 27 Dec** (the owner, 26 Dec: "Go live with lay book"; ledger `lay-book-live-1226`; stage `pilot`),
  through its own trader (`laybook/live.py`) and at GBP1,000 of liability a day at most. What to expect of it is the figure
  at that size, not the GBP+41.45 or GBP+50.30 above: GBP+25.40 a day at the SP (90% +18.69 to +31.75), GBP+20.33 (+4.79
  to +37.47) closed as the order Betfair takes, on 39 days from 12 Nov to 21 Dec on the price served then (ledger
  `lays-small-1226`), and less on a day the backs leave it less. Replays are kinder than real fills. Its forward test is
  `lay-book-forward-1227`.
- **Next move, Stage 1** (`micro-next-move-1111`, research-query 43050471729). Data: 6 greyhound days, 685 markets,
  4.29m book rows, 4 test days walk-forward. Every pair beat the baseline on every test day:

  | Model | Next-change gain (mnats a row) | Accuracy when the mid moved |
  |---|---|---|
  | LightGBM | +72.8 | 65.2% |
  | Queue imbalance alone | +42.9 | 62.2% |
  | Markov chain | +42.4 | 61.6% |
  | Kalman fair price | +36.6 | 61.2% |

  Baseline accuracy: 52.4%. Not yet counted: the sealed days 12-18 Nov decide
  (`micro-next-move-1111-sealed`, run on 19 Nov). A forecast is not a profit: a mid move is usually half a tick, and
  a taker pays a whole tick plus costs. Stage 2 asks whether quoting only where the model expects no adverse move
  pays after queue position, latency and costs.

## The racing² Quant Core build prompt v2 (the owner, 11 Nov 2026)

The owner's v2 build prompt (a spec for a new sport-agnostic system: five engines, a truth layer, a discovery loop) is
kept outside this public repository. It is in the claude.ai skill `r2quant-frontier`, which loads in every session,
and in the private wiki (`tomwilson41986/wiki`, `quant-trading/`). This section records only what it adds here.

**Precedence.** This repository's CLAUDE.md and the owner's dated decisions win; the build prompt applies wherever
they are silent. The one conflict found is that the prompt has the owner sign off every move to pilot or scale (its
Sections 20.9 and 21.6), while the desk is autonomous inside the `DESK_*` envelope (decision 1 above). Both agree that
no LLM places orders or sets limits.

**What it adds that the repository lacks.** A search on 11 Nov found no `markout`, `Ville`, `e_value`, `SAFFRON` or
commit-reveal code, and no null or injection tests.

| Prompt section | What it adds | Where it would land here |
|---|---|---|
| 18.11 markouts | the price move after each fill, at fixed horizons and to the close | the high-frequency track's Stage 2: the measure of the adverse selection behind the mid quotes' losses (ledger lines 584, 590) |
| 18.14 pessimistic fill rule | a passive order fills only once the volume traded after it exceeds the queue ahead plus its own size | the Stage 2 simulator's default |
| 22.5 Ville bankroll, confidence sequences | forward reads valid at any stopping time | paper stages, beside the deflated Sharpe rule (an owner review: it touches the gate) |
| 22.6 commit-reveal | the forecast's hash written before decision time | paper stages (`desk/trials.py` pins the gate's hash, not the forecasts) |
| 22.7 null and injection tests | the research pipeline's own false-positive rate and power | `research/micro` (a time-slide null beside the sealed read, registered before it) and the desk's walk-forward |
| 21.5 online false discovery rate | an error budget for a stream of agent tests | `desk/trials.py` |
| 1, 19.5 DLL | log-likelihood gain over the market in nats, one number for edge | the next-move test already scores in millinats; extend it to the win models against the close |

Each item is opened only as a registered test or an owner-reviewed change, as every desk change is.
