# Undervisited Radar

An entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` (Python 3.13, standard library only, no network) reads one snapshot
of small Roblox games and writes the up-to-ten eligible games (under 25,000
visits) most likely to pass 100,000 visits within the next 30 days, likeliest
first. It reads `/input/<id>.in` and writes `/output/<id>.out`
(or takes both paths as arguments for local testing).

How it picks:

- **Spike cleaning, on real history only.** A day over 3x the median of the
  three days before it is a one-day spike; it and its fading tail are replaced
  by the baseline. Only the days since release count as history, so the zeros
  before a launch never fake a growth trend.
- **Robust trend.** Weekly growth from the log ratio of second-half to
  first-half median daily visits on the cleaned series, plus the log-linear
  slope of the last ten days.
- **A fitted forecast.** Least-squares fits on the twelve public practice
  snapshots map trend, current level, favourites share and session length
  onto the log daily visit rate over the next 30 days. Fresh launches
  (four days of history or fewer) get their own, more cautious model with a
  launch-ramp feature and a cap on the level it trusts. Each game's breakout
  chance is the normal tail of clearing the daily rate it still needs to
  reach 100,000.
- **Reading the week.** The median weekly growth of established eligible
  games sets the mood: in a week that cold nothing breaks out, so the answer
  is the empty list; a cold week gets a short list, a hot week the full ten.
  Names, creators, ids and dates carry no signal and are never used.

On the public examples it scores 92/100: the worked example plus eleven of
the twelve practice snapshots pass (only p02, at 0.387 against a 0.4 bar,
misses). The slowest case runs in about 0.06 s against a 2 s cap, and
repeated runs are byte-identical.

## License

MIT — see `LICENSE`.
