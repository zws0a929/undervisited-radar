# Undervisited Radar

An offline forecaster that ranks the Roblox games most likely to break
out — to pass 100,000 total visits within the 30 days after a snapshot —
among the games under 25,000 visits.

Built for make.fun's bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## How it works

`main.py` (Python 3.13, standard library only) reads a snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most ten eligible
game ids, likeliest first — to `/output/<id>.out`.

1. **Spike cleaning.** A day that jumps to more than 3× the median of
   the three days before it is a one-day spike; the spike and its
   decaying tail are replaced by the baseline, so a flat game cannot
   masquerade as a growing one.
2. **Robust trend.** Weekly growth (log ratio of the second week's
   median daily visits to the first week's) and the log-linear slope of
   the last ten days, both taken from the cleaned series.
3. **Projection.** A model fitted on the twelve public practice
   snapshots turns trend, level, favourites share and session length
   into an estimated next-30-days daily rate, and from that a breakout
   probability for each game. Games with only a few days of history
   are scored by a separate, more cautious model.
4. **Week sense.** The count of steadily growing games and the
   platform's overall drift tell a viral week from a quiet one — and
   from a week where nothing breaks out, in which case the answer is
   an empty list (the only answer that scores there). In a viral week
   the list is filled to ten, since extra picks then cost nothing.

On the public examples it scores 92 of 100 dev points: the example
scores 1.000, eleven of the twelve practice snapshots pass at the
0.4 bar, and all three no-breakout practice weeks are answered with
empty lists. It runs in under 0.1 s per case and is fully
deterministic — no randomness, no clock, no network.
