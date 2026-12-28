# Self-hosted runners on the UK server

Betfair refuses logins from GitHub's own runners, so every Betfair job runs on the UK server. Each job needs its own
runner, because a runner takes one job at a time and these jobs run all day.

Each sport is kept apart (the owner, 3 Nov 2026):
- horse racing on the live runner, and nothing else there;
- all football on `football`;
- greyhounds on `paper-models`;
- the other sports' nightly reads on `data`.

The guard tests fail if anything but horse racing runs on the live runner, or a football process appears outside
`football-trade.yml`.

| Runner label | Workflow | Runs | Key |
|---|---|---|---|
| `vars.BETFAIR_RUNNER` (exists) | `live-trade.yml`, `live-record.yml`, `betfair-prices.yml`, `tote-probe.yml`, `runner-diagnose.yml` | horse racing only: the live trader, its records, the UK/IE and other horse racing price files, the Tote | live (trader only) |
| `football` | `football-trade.yml` (disabled since 4 Dec 2026); `morning-models.yml` trade and settle from 14 Dec 2026 (the owner: "Reuse the football runner"; football-trade.yml refuses to start while they share it); `lay-book.yml` from 26 Dec 2026, 03:35 UTC to 07:45 UK at the latest and 23:05 UTC to settle (`laybook/live.py`); `football-warehouse.yml`'s fetch at 05:12 UTC (disabled since 4 Dec 2026: switched on again, in winter it waits for the lay book and can skip its night). The lay book needs the runner from 03:35 UTC: move it before `football-trade.yml` runs here again | 05:40 UTC for 23.5 h: all football. The trader, every Betfair match recorded and paper-traded, the football book records, the line-ups collector | live for a trader only when switched on (`FOOTBALL_LIVE`, `MORNING_LIVE`, `LAY_BOOK_LIVE` = `yes`); delayed for the rest |
| `paper-models` | `paper-models.yml`, `greyhound-prices.yml` | greyhounds. By day (05:45 UTC to 21:30 UK): the paper trader, book recorders, early lay and the racing census. By night (22:35 to 05:15 UTC): Betfair's greyhound price files | live for the greyhound trader and book recorder; delayed for the rest |
| `data` | `other-data.yml` | 22:30 UTC nightly, about 75 minutes: every sport's market census, tennis odds, Betfair Historic Data | delayed |
| `streams` (its own machine) | `sports-stream.yml` | by hand for now (a schedule once Betfair confirms the key's limits): every sport's main market (MATCH_ODDS, WIN, MONEY_LINE) on the Exchange Stream, two hours before the start to the close | live, read-only (no delayed key opens the stream) |
| `us` (`vultr-us`, a US machine) | `us-stream.yml` | from 13:47 UTC through the US night: the US markets on the Exchange Stream, read-only, and the US bettor (on paper from 27 Dec 2026) | live |
| `us-paper` (`vultr-us-paper`, a US machine) | `us-tom-paper.yml`'s watch, 14:06 to 14:26 UTC (once its forecast has run) to 04:45 UK at the latest; `hold-us-paper.yml` the rest of the day | the US paper trader's watch; a job that only keeps the machine busy (below) | live, read-only (the watch); none (the hold) |

## Two machines answer to `self-hosted`

`vars.BETFAIR_RUNNER` is the generic label `self-hosted`. The UK server (`ashcroft`) has it, and so has
`vultr-us-paper`, which was registered with the default labels beside `us-paper`. A waiting job goes to whichever is
free first. Three things keep the UK server's jobs off the US machine:

- **The guard.** Every job on `vars.BETFAIR_RUNNER` stops at its first step unless the runner is the UK server by name.
- **The retry.** `live-trade.yml`, `live-record.yml` and `betfair-prices.yml` then ask for the same run again, a minute
  later, at most 8, 8 and 5 times.
- **The hold** (`hold-us-paper.yml`, `scripts/hold_runner.py`, 26 Dec 2026). A job on `us-paper` that does nothing but
  keep the machine busy. It lets go within about a minute when the watch waits for the machine, always at 13:45 UTC
  (nothing is held to 14:25; the watch is scheduled at 13:53), and queues behind the watch again. By hand: **Actions >
  Hold the US paper machine > Run workflow**; to free the machine, cancel the run.

A job must not be left waiting for `self-hosted` through the day: when the hold lets go for the watch, the US machine
takes the longest waiting job it can. So `live-record.yml` runs at 21:31 UTC, after the trader, not from 10:10 behind it.
A new job on `us-paper` needs its workflow added to `scripts/hold_runner.py` (`tests/test_hold_runner.py` says so).

**The cure** (the owner, on that machine as the user its runner runs as, between 05:00 and 13:30 UTC, the hold's run
cancelled first): register it again with its own label alone. The removal and registration tokens are on **Settings > Actions > Runners** (the runner's **Remove**, and
**New self-hosted runner**).

```bash
cd ~/actions-runner-us-paper && sudo ./svc.sh stop && sudo ./svc.sh uninstall && ./config.sh remove --token <removal token>
./config.sh --unattended --url https://github.com/tomwilson41986/ashcroft --token <registration token> \
  --name vultr-us-paper --labels us-paper --no-default-labels --work _work
sudo ./svc.sh install "$(id -un)" && sudo ./svc.sh start
```

Then disable `hold-us-paper.yml` (**Actions > Hold the US paper machine > ... > Disable workflow**).

## Set up the three new runners (on the server, as the live runner's user)

0. **Merge PR #184 first.** GitHub runs scheduled workflows only from the default branch
   (`claude/scrape-horse-racing-results-vaHKc`). Until then `football-trade.yml` does not exist there, and
   `paper-models.yml` there still starts the football trader on paper.
1. Get a registration token. In GitHub, go to the repository's **Settings > Actions > Runners > New self-hosted
   runner** and copy the token from the "Configure" step. Each token is valid for one hour and can register all three
   runners.
2. Put `scripts/setup_runner.sh` on the server, then run it once for each label. The repository is private, so use
   whichever way in works. One option is the live runner's own checkout, after a live job has run on the merged branch:
   `ls ~/actions-runner*/_work/ashcroft/ashcroft/scripts/setup_runner.sh`. Another is to paste the file into
   `~/setup_runner.sh` with an editor.

   ```bash
   bash ~/setup_runner.sh football
   bash ~/setup_runner.sh paper-models
   bash ~/setup_runner.sh data
   ```

   Each run does the following:
   - downloads runner v2.338.2 and checks it against GitHub's SHA-256;
   - asks for the token;
   - registers the runner with only its own label;
   - installs it as its own service.

   It leaves the live runner alone.
3. Check in **Settings > Actions > Runners** that all three runners show **Idle**. The labels must read
   `football`, `paper-models` and `data`, with no `self-hosted`.
4. Start the jobs. Either wait for the schedules, or go to **Actions > Football trading > Run workflow** and
   **Actions > Paper models > Run workflow**.

### Two things the script guards

- **Only its own label.** The runners are registered with `--no-default-labels`. If `BETFAIR_RUNNER` is
  `self-hosted`, a new runner with the default labels could otherwise take the live horse trader's job.
- **No shared runner.** Each workflow stops if its label is the same as the live runner's. `football-trade.yml` also
  stops if its label is the same as the paper models' runner.

## The all-sports stream recorder (its own machine)

`sports-stream.yml` records the main market of every event in every sport from Betfair's Exchange Stream
(`allsports/stream.py`). It is meant for a new machine, not the UK server: it is the biggest writer of all the jobs,
and the live trader must not share its disk or bandwidth. The machine must be one Betfair accepts logins from.

Under Betfair's limits:
- at most 190 markets a connection (Betfair's default subscription limit is 200);
- at most `vars.STREAM_CONNECTIONS` connections (default 2), so the horse and greyhound streams on the same key keep
  room. Raise it only once Betfair has confirmed the key's connection and subscription limits;
- markets wanted beyond that are left out, the furthest from their start first, and counted (`left_out` in
  `betfair_live/<day>/status_sports_stream.json`).

The sizing comes from `allsports/census.py`, nightly in `other-data.yml`: every market of the next 24 hours with its
start time, and the most open at once per sport (`betfair_live/<day>/census_streams.json`). How long a market stays
open after its start is assumed per sport (`LIVE_MINUTES`) until the recorder's own closing times replace it.

Set up (a UK machine, x86_64 Ubuntu; e.g. AWS eu-west-2 t3.small, 30 GB disk, SSH open to your own IP only):

```bash
curl -fsSLO https://raw.githubusercontent.com/tomwilson41986/ashcroft/claude/scrape-horse-racing-results-vaHKc/scripts/setup_stream_machine.sh
bash setup_stream_machine.sh
```

It installs the packages, sets the clock to UTC, adds swap, checks Betfair answers from the machine and registers two
runners, `streams` and `data` (the nightly census has had no runner since 3 Nov). Then **Actions > Every sport's main
markets on the Exchange Stream > Run workflow**, hours 0.25 for a first test.

## Real football stakes

`football-trade.yml` stays on paper, on the delayed key, until the repository variable `FOOTBALL_LIVE` is `yes`.
Set it at **Settings > Secrets and variables > Actions > Variables**.

With it set, the trader takes the live key and bets GBP2 a bet, GBP2 a match and GBP20 a day (`live_limits` in
`football/live_config.json`). Every other match stays on paper on the same feed.

To stop new bets within a minute, create the S3 object `football/STOP`. To stop everything, cancel the run.

## Capacity

Before the first real run, a simulated day of 3,000 markets through the feed used:
- about 205 MB of peak memory;
- about 30 Betfair calls a minute;
- under 6 seconds per loop.

The script prints free memory and disk before it installs. The football job writes up to about 750,000 book rows a
day under `~/.ashcroft/football/exchange/` and copies them to S3. Prune old local days if the disk is small.

## Remove a runner

```bash
cd ~/actions-runner-football && sudo ./svc.sh stop && sudo ./svc.sh uninstall && ./config.sh remove --token <a removal token>
```

The removal token comes from the same GitHub page, from the runner's **Remove** option.
