# Undervisited Radar — which small games are about to blow up?

![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kampungamanah/undervisited-radar/rank.svg)
![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kampungamanah/undervisited-radar/reward.svg)

Built for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
The task: read one snapshot of game records (name, creator, total visits,
favorites, average session length, days since release, and the last 14 days
of daily visits), and write a ranked shortlist of at most ten games that are
still under 25,000 total visits but look likely to pass 100,000 within the
next 30 days. Naming nobody is allowed — and sometimes right.

## The idea in one paragraph

A breakout needs two things: a daily-visit level that is already within
reach of the roughly 2,500–3,300 visits a day the next month demands, and
growth that keeps compounding long enough to get there. Most small games
that look exciting fail the second test — one spike day, a launch that is
already fading, growth with no staying power behind it. So the program
estimates, for every eligible game, a probability of breaking out, from its
level, its growth slopes, a 30-day projection in which momentum fades toward
the platform's own drift, and the staying-power signals (favorites per visit,
session length). It also reads the week itself: the median slope of the
established games says whether the platform is surging, flat, or shrinking,
and in a shrinking week the shortlist is empty.

## How the pieces fit

- `features.py` turns one game record into 32 numbers: last-3-days level
  (geometric mean, so a spike day is damped), log-linear growth slopes over
  14 days, 7 days, and recency-weighted; spike and last-day-jump measures;
  day-to-day consistency; the rising floor of the last week; age and history
  length; headroom to 100,000; and three 30-day projections that decay the
  game's growth toward the platform drift at different speeds — a game that
  only breaks out if growth never fades is scored below one that breaks out
  even when the fade is fast.
- `model.py` is a logistic model over those features. Its weights were
  fitted on the twelve public practice snapshots from the bounty kit (2,325
  eligible games, 68 breakouts) with light L2 regularisation, and validated
  by leaving one whole snapshot out at a time, so the estimate is honest
  about unseen weeks.
- `main.py` does the file I/O (`/input/<id>.in` → `/output/<id>.out`,
  overridable with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`) and decides
  how many games to name. Extra names cost points once the list outgrows the
  real number of breakouts, so the length maximises the expected score under
  the contest's rank-discount formula, using the summed probabilities as the
  expected breakout count. If the platform drift is strongly negative, or
  even the best candidate is a long shot, the answer is an empty list.

## What the practice snapshots say

On the kit's twelve practice weeks plus its worked example, run through the
kit's own checker, the program passes 10 of 13 at the dev bar — including
all three weeks where nothing broke out (answered empty) and the worked
example exactly. Leave-one-snapshot-out, the mean score across the twelve
practice weeks is about 0.62, with every no-breakout week at 1.0. Synthetic
checks behave as intended: a steadily compounding game and a rising new
launch outrank a one-day spike, a flat game at 800 visits a day, and a
fading launch by a wide margin.

## Running it

Python 3.13, standard library only, no network, deterministic, and fast —
the whole 13-example dev set runs in about half a second against a 2-second
per-test cap.

```sh
python3 main.py
```

## License

MIT — see `LICENSE`.
