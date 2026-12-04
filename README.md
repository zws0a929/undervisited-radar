# Undervisited Radar

A forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of small Roblox games, it names the under-25,000-visit games
most likely to reach 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) reads a snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

1. **Spike scrubbing.** A day over 3x the median of the three days before it
   is treated as a one-day spike; the spike and its decaying tail are replaced
   by the local baseline, so a single viral day cannot fake growth.
2. **Trend + level.** Each game is summarised by its weekly log growth, the
   log-linear slope of its last ten days, its recent daily level, its
   favourites share and its session length. A least-squares fit on the twelve
   public practice weeks maps these to the log of the next-30-days daily
   rate, and the breakout probability is the normal tail above the daily
   rate the game still needs to reach 100,000.
3. **New games get their own fit.** With four or fewer days of history every
   launch looks steep, so launches are scored on launch level (capped — a
   gigantic first day usually fades), favourites share, session length and
   the whole launch ramp instead.
4. **Week sense.** The median weekly growth of the established games says
   what kind of week it is: a sharply falling platform means almost nothing
   breaks out, so the answer is the empty list; a surging platform fills
   the list to ten; in between, only the surest few are named.

The program is fully deterministic — no randomness, no clock, no network —
and runs in well under a second per snapshot.

Local dev check with the kit's checker: 92/100 (the worked example and 11
of the 12 practice snapshots pass at bar 0.4; only p02 falls short, at
0.296).

## Files

- `main.py` — the whole entry
- `LICENSE` — MIT
