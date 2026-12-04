"""Historic data for the prospective models beyond UK/IE horse racing (the owner's ask, 3 Oct 2026).

One module a source, each with the same two halves:

- ``fetch``: the source's raw files, as published, into s3://$CAPTURE_BUCKET/sources/<source>/raw/..., one file at a
  time, resumable (what the store already holds is not fetched again, except the recent days or the current season,
  which the source may still revise), within a time budget;
- ``build``: the raw files read into one tidy table a year (or season), s3://$CAPTURE_BUCKET/sources/<source>/<table>_
  <year>.parquet, which the research reads.

| Module | Source | For the model of | Needs |
|---|---|---|---|
| ``gbgb`` | api.gbgb.org.uk (the Greyhound Board of Great Britain's results) | UK greyhounds | nothing |
| ``football`` | football-data.co.uk (results, match stats, opening and closing odds incl. Pinnacle and Betfair) | football | nothing |
| ``openfootball`` | openfootball's football.json (CC0 results of the main European leagues) | football (cross-check) | nothing |
| ``api_football`` | API-Football (fixtures, status, kick-off, venue, cups and internationals) | football | ``API_FOOTBALL_KEY`` |
| ``api_football_history`` | API-Football's finished matches of the 22 divisions: line-ups, events, player statistics | football | ``API_FOOTBALL_KEY`` |
| ``tennis`` | Jeff Sackmann's ATP/WTA files (the archive mirror) and TML's ATP (match stats) | tennis | nothing |
| ``tennis_odds`` | tennis-data.co.uk (results with closing odds; its Cloudflare refuses GitHub's runners) | tennis | the UK server |
| ``puntingform`` | api.puntingform.com.au (Australian form and results) | Australian racing | ``PUNTINGFORM_API_KEY`` |
| ``sportmonks`` | Sportmonks (the owner's Pro plan with the xG bundle, 24 Nov 2026): 13 xG measures and 86 statistics a match, 35 leagues, 2024/25 on | football | ``SPORTMONKS_API_TOKEN`` |
| ``wyscout_public`` | the Wyscout public match events (Pappalardo et al. 2019, CC BY 4.0): every event with pitch positions, 1,941 matches | football (location-based metrics) | nothing |
| ``greyhound_prices`` | Betfair's greyhound price files in the S3 archive (BSP, morning/pre-play WAP and volume) | greyhounds | the UK server's archive |

Betfair's own historic prices for these sports are ``betfair_historic.py`` (Betfair's Historic Data service), and its
live books ``betfair_recorder.py``: both need a Betfair login, so they run on the UK server.

``python source_data.py --source gbgb --fetch --build --max-minutes 300``
"""

#: the quick sources first: a shared --max-minutes then leaves the rest to the greyhound backfill
#: football (football, openfootball, api_football, sportmonks) left "all" on 4 Dec 2026 (the owner: "stop our football trading and
#: all associated functionality"); each still runs when named
SOURCES = ("tennis", "puntingform", "greyhound_prices", "gbgb")
#: named on their own, not in "all": tennis_odds runs from the UK server
#: api_football_history: the line-up/event/player backfill, run by name with --from (source-data.yml dispatch)
#: wyscout_public: the CC BY 4.0 Wyscout match events (2017/18, one fixed release), fetched once by name
OTHER_SOURCES = ("tennis_odds", "football", "openfootball", "api_football", "sportmonks", "api_football_history", "wyscout_public")
