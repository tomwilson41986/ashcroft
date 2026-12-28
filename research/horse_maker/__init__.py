"""Should the live horse trader offer a price and wait (a resting back) instead of taking the best back? Read-only
research on the horse WIN markets' Exchange Stream record (research/horse_stream_record.py); nothing here places,
changes or cancels an order, and nothing in trading/ or model/ imports it.

- ``stream``: the recorded parts read line by line into market changes, each market's book rebuilt (the full ladder
  and the money traded at each price), per-runner time series of the best three backs and lays, and the replay that
  feeds simulated resting orders;
- ``fill``: the conservative queue-aware fill of a resting BACK;
- ``arms``: the counterfactual arms on the live trader's own backs, closed at the BSP after the non-runners' cuts and
  2% commission on a market's net win, and their scoring (paired GBP a day, bootstrap by day, deflated Sharpe).
"""
