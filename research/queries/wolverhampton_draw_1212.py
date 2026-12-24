"""Stall draw of the Wolverhampton card of 12 December 2026 (read-only): race time, saddlecloth number and stall.

That card is a sealed test. This query selects those three columns only: no finishing position, time, price or comment is read or
printed, and rows are ordered by race time and saddlecloth number, never by finishing order.
"""
import sqlite3
conn = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
rows = conn.execute("""SELECT DISTINCT race_time, card_no, stall FROM race_results
                       WHERE race_date = '2026-12-12' AND lower(track) LIKE '%wolverhampton%' ORDER BY race_time, card_no""").fetchall()
print("race,cloth,stall")
for r in rows: print(*("" if v is None else v for v in r), sep=",")
print("rows", len(rows), "races", len({r[0] for r in rows}), "no number", sum(r[1] is None for r in rows), "no stall", sum(r[2] is None for r in rows))
