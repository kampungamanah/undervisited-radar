"""Feature extraction for one game record in a snapshot.

Every feature is computed from the record itself plus the platform drift
of its snapshot (the median growth slope of the established games), so a
game is always judged against the week it was seen in.  Standard library
only, deterministic, no network.
"""

import math
import statistics


def log_slope(daily, start=0, weighted=False):
    """Slope per day of a log-linear fit over the nonzero daily counts.

    Days before release carry a 0 and are skipped.  The weighted variant
    counts recent days more, so a turn in the last week shows up sooner.
    """
    pts = [(i, math.log(v + 1)) for i, v in enumerate(daily) if v > 0 and i >= start]
    if len(pts) < 3:
        return 0.0
    if weighted:
        ws = [1.0 + 0.25 * (p[0] - pts[0][0]) for p in pts]
        sw = sum(ws)
        mx = sum(w * p[0] for w, p in zip(ws, pts)) / sw
        my = sum(w * p[1] for w, p in zip(ws, pts)) / sw
        den = sum(w * (p[0] - mx) ** 2 for w, p in zip(ws, pts))
        if not den:
            return 0.0
        return sum(w * (p[0] - mx) * (p[1] - my) for w, p in zip(ws, pts)) / den
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def platform_drift(games):
    """Median growth slope of the established (25,000+ visits) games.

    In a viral week the whole platform drifts up, established games
    included; in a week where nothing breaks out it drifts down hard.
    That makes this one number a read on what kind of week the snapshot
    is, which no single small game can give.
    """
    established = [g for g in games if g.get("visits", 0) >= 25000]
    if len(established) < 10:
        return 0.0
    return statistics.median(log_slope(g["daily_visits"]) for g in established)


def _projected_final(game, level, slope, drift, retention):
    """Visits after 30 more days if growth fades toward the drift.

    The daily growth rate starts at the game's measured slope and each
    day keeps only `retention` of its excess over the platform drift,
    so a fast fade (0.94) and a slow fade (0.98) bracket how long the
    current momentum has to last for the game to reach 100,000.
    """
    total = 0.0
    current = level
    growth = slope
    for _ in range(30):
        growth = drift + (growth - drift) * retention
        current *= math.exp(max(-0.35, min(0.35, growth)))
        total += current
    return game["visits"] + total


def game_features(game, drift):
    """The 32 features the ranking model reads, in model order."""
    daily = game["daily_visits"]
    n = len(daily)
    last3 = sum(daily[-3:]) / 3
    last7 = sum(daily[-7:]) / 7
    prev3 = sum(daily[-6:-3]) / 3 if n >= 6 else last3

    slope14 = max(-0.3, min(0.4, log_slope(daily)))
    slope7 = max(-0.3, min(0.4, log_slope(daily, max(0, n - 7))))
    slope_w = max(-0.3, min(0.4, log_slope(daily, 0, weighted=True)))

    fav_ratio = min(0.2, game["favorites"] / max(1, game["visits"]))
    session = min(40.0, float(game["avg_session_min"]))
    age = max(1, game["days_since_release"])
    active_days = sum(1 for v in daily if v > 0)

    # Geometric mean of the last three days: the current level, with a
    # single spike day damped instead of taken at face value.
    level = max(math.exp(sum(math.log(v + 1) for v in daily[-3:]) / 3) - 1, 1.0)

    proj_fast = _projected_final(game, level, min(slope14, 0.18), drift, 0.94)
    proj_slow = _projected_final(game, level, min(slope14, 0.18), drift, 0.98)
    proj_weighted = _projected_final(game, level, min(slope_w, 0.18), drift, 0.96)

    median7 = statistics.median(daily[-7:])
    spike = math.log((max(daily) + 1) / (median7 + 1))
    last_jump = math.log((daily[-1] + 1) / (prev3 + 1))
    ups = [1 if daily[i] > daily[i - 1] else 0 for i in range(1, n) if daily[i - 1] > 0]
    consistency = sum(ups) / len(ups) if ups else 0.5

    need_per_day = (100000 - game["visits"]) / 30.0
    peak_age = (n - 1) - max(range(n), key=lambda i: daily[i])
    floor7 = min(daily[-7:])
    floor_prev = min(daily[-14:-7]) if n >= 14 else floor7

    return [
        math.log10(last3 + 1),
        math.log10(game["visits"] + 1),
        slope14 * 10,
        slope7 * 10,
        math.log((last3 + 3) / (prev3 + 3)),
        fav_ratio * 10,
        session / 10,
        math.log10(age),
        min(active_days, 14) / 14,
        math.log10(proj_fast / 100000),
        math.log10(proj_slow / 100000),
        spike,
        last_jump,
        consistency,
        math.log10(need_per_day / (last3 + 1)),
        slope14 * fav_ratio * 100,
        slope14 * session / 10,
        drift * 100,
        math.log10(last7 + 1),
        1.0 if age < 14 else 0.0,
        math.log10(level + 1),
        slope_w * 10,
        (slope7 - slope14) * 10,
        math.log10(proj_weighted / 100000),
        peak_age / 14,
        math.log10(floor7 + 1),
        math.log((floor7 + 3) / (floor_prev + 3)),
        game["visits"] / 25000,
        fav_ratio * session / 10,
        1.0 if age <= 7 else 0.0,
        math.log10(need_per_day),
        slope14 * math.log10(age),
    ]
