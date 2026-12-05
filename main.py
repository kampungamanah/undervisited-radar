#!/usr/bin/env python3
"""Undervisited Radar: rank the small games likeliest to break out.

Reads each snapshot in MAKEFUN_INPUT_DIR (default /input) as
{"snapshot_date": ..., "games": [...]} and writes the matching answer
in MAKEFUN_OUTPUT_DIR (default /output) as {"ranked": [...]}: at most
ten ids of games under 25,000 total visits, likeliest to pass 100,000
visits within 30 days first.  An empty list means nothing in the
snapshot looks like breaking out.

Method: every eligible game gets a breakout probability from the
logistic model in model.py over the features in features.py (current
level, growth slopes, 30-day projections with fading momentum,
favorites ratio and session length as staying power, headroom to
100,000, and the platform drift of the whole snapshot).  The list
length is then chosen to maximise the expected score under the
contest's rank discount, and a snapshot whose platform is drifting
down hard is answered with an empty list.  Python 3.13 standard
library only; deterministic; no network.
"""

import json
import math
import os

from features import game_features, platform_drift
from model import breakout_probability

ELIGIBLE_LIMIT = 25000
MAX_PICKS = 10
# Median established-game slope below this marks a week where the whole
# platform is shrinking; on the practice snapshots those weeks had no
# breakouts at all, and naming games there scores zero.
DRIFT_GATE = -0.016
# Below this probability even the best candidate is not worth naming.
MIN_PROBABILITY = 0.04


def ranked_picks(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift < DRIFT_GATE:
        return []
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_LIMIT:
            continue
        try:
            probability = breakout_probability(game_features(game, drift))
        except (KeyError, TypeError, ValueError):
            # One malformed record must not sink the whole snapshot.
            continue
        scored.append((game["id"], probability))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[1], item[0]))
    if scored[0][1] < MIN_PROBABILITY:
        return []
    return [game_id for game_id, _ in scored[: _best_length(scored)]]


def _best_length(scored):
    """List length with the highest expected score.

    A correct pick at rank i earns 1/log2(i+1); the score is divided
    by that sum over max(list length, number of breakouts, capped at
    10).  Expected breakouts are estimated by summing every eligible
    game's probability.  One extra pick beyond the optimum is kept:
    the probability sum understates the breakout count on held-out
    practice snapshots, and the extra pick covered that gap.
    """
    expected_breakouts = min(10.0, sum(p for _, p in scored))
    best_length = 1
    best_value = -1.0
    for length in range(1, MAX_PICKS + 1):
        earned = sum(
            scored[i][1] / math.log2(i + 2)
            for i in range(min(length, len(scored)))
        )
        divisor = sum(
            1.0 / math.log2(i + 2)
            for i in range(max(length, int(round(expected_breakouts))))
        )
        value = earned / divisor if divisor else 0.0
        if value > best_value:
            best_value = value
            best_length = length
    return max(1, min(MAX_PICKS, best_length + 1, len(scored)))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as handle:
                snapshot = json.loads(handle.read())
            picks = ranked_picks(snapshot)
        except (OSError, ValueError, KeyError, TypeError):
            picks = []
        answer = {"ranked": picks}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
