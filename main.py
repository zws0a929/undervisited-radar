"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the
input file and writes {"ranked": [...]} -- at most ten eligible game ids,
likeliest breakout first -- to the output file.

How it works, in outline:

* One-day spikes are removed first. A spike is a day that jumps to more
  than three times the median of the three days before it; the spike day
  and the decaying days that follow it (while they stay above 1.6x that
  baseline) are replaced by the baseline. Without this, a spike's decay
  tail inflates every short-window average and makes a flat game look
  like a rocket.
* For each game, two robust trend measures are taken from the cleaned
  series: the log ratio of the median of the second week to the median
  of the first week (weekly growth), and the log-linear slope of the
  last ten non-zero days. Both use medians, so a few noisy days cannot
  move them much.
* A fitted log-linear model turns trend, level, favourites share and
  session length into an estimate of the game's average daily visits
  over the next thirty days. The breakout probability is the chance
  that estimate reaches the daily rate the game still needs to hit
  100,000 total visits, under a normal model for the (log) ratio.
  Games with only a few days of history get a separate, more cautious
  model: a launch ramp looks steep for every new game, so their slope
  is not trusted.
* The week itself is measured, too. The number of established games
  growing steadily (weekly growth between 0.08 and 0.28 a day) and the
  median growth of the whole platform separate viral weeks from quiet
  ones and, crucially, from weeks where nothing breaks out. When the
  platform shows almost no steady growers and is drifting down, the
  answer is an empty list: on a no-breakout week any pick scores zero.
  In a viral-looking week the list is filled to ten, because extra
  picks there cost nothing -- the denominator is already ten deep.

Only the standard library is used. No network, no clock, no random
numbers: the same input always produces the same bytes.
"""

import json
import math
import os
import statistics
import sys

# --- fitted constants (fit by least squares on the 12 public practice
# snapshots; the first set is for games with at least five days of
# history, the second for newer games) ---
_EST_W = (-0.197, -1.519, 5.172, 1.05, 0.137, 0.082, -0.062,
          2.517, 1.181, -0.079, 0.896)
_EST_SIGMA = 0.546
_NEW_W = (-0.409, 4.868, 0.476, -0.201, -0.212, 0.366)
_NEW_SIGMA = 0.926
_PICK = 0.20          # minimum breakout probability to list a game
_VIRAL_STRONG = 18    # strong-grower count that marks a viral week
_QUIET_STRONG = 2     # at or below this, with a falling platform: empty


def _med(values):
    """Median of a list of numbers, 0.0 when it is empty."""
    vals = [v for v in values if v > 0]
    if not vals:
        return 0.0
    return float(statistics.median(vals))


def _clean_spikes(daily):
    """Replace one-day spikes (and their decay tail) by the baseline.

    A spike starts on a day more than three times the median of the
    three preceding non-zero days. From there, every following day
    that is still above 1.6 times that baseline is part of the spike's
    tail and is replaced by the baseline value.
    """
    out = list(daily)
    n = len(out)
    i = 1
    while i < n:
        if out[i] > 0:
            prev = [v for v in out[max(0, i - 3):i] if v > 0]
            base = float(statistics.median(prev)) if len(prev) >= 2 else 0.0
            if base > 0 and out[i] > 3.0 * base:
                j = i
                while j < n and out[j] > 1.6 * base:
                    out[j] = base
                    j += 1
                i = j
                continue
        i += 1
    return out


def _log_slope(values):
    """Log-linear slope per day over the given values (at least 3)."""
    if len(values) < 3:
        return 0.0
    xs = list(range(len(values)))
    ys = [math.log(v) if v > 0 else 0.0 for v in values]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _game_stats(game):
    """Robust per-game features from the (cleaned) daily series."""
    daily = _clean_spikes(game.get("daily_visits") or [])
    half = 7 if len(daily) >= 14 else max(1, len(daily) // 2)
    first = _med(daily[:half])
    second = _med(daily[half:])
    if first > 0 and second > 0:
        grow = math.log(second / first) / 7.0
    else:
        grow = 0.0
    grow = max(-0.15, min(0.30, grow))
    nz = [v for v in daily if v > 0]
    level = _med(nz[-5:])
    slope = _log_slope(nz[-10:])
    slope = max(-0.20, min(0.35, slope))
    visits = game.get("visits") or 0
    fav = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    return {
        "level": level,
        "grow": grow,
        "slope": slope,
        "fav": fav,
        "sess": max(0.5, float(game.get("avg_session_min") or 0.0)),
        "age": max(1, int(game.get("days_since_release") or 1)),
        "visits": visits,
        "ndays": len(nz),
    }


def _phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _breakout_prob(stats, strong, med_all):
    """Estimated probability this game passes 100,000 visits in 30 days."""
    level = stats["level"]
    if level <= 0:
        return 0.0
    log_sess = math.log(stats["sess"])
    log_age = math.log(stats["age"])
    if stats["ndays"] >= 5:
        quality = 8.0 * stats["fav"] + 0.4 * log_sess
        w = _EST_W
        mu = (w[0] + w[1] * stats["grow"] + w[2] * stats["slope"]
              + w[3] * stats["fav"] + w[4] * log_sess
              + w[5] * log_age + w[6] * math.log(level)
              + w[7] * stats["grow"] * quality
              + w[8] * stats["slope"] * quality
              + w[9] * strong / 10.0 + w[10] * med_all * 10.0)
        sigma = _EST_SIGMA
    else:
        w = _NEW_W
        mu = (w[0] + w[1] * stats["fav"] + w[2] * log_sess
              + w[3] * math.log(level) + w[4] * log_age
              + w[5] * strong / 10.0)
        sigma = _NEW_SIGMA
    need_per_day = (100000.0 - stats["visits"]) / 30.0
    if need_per_day <= 0:
        return 0.0
    return _phi((mu - math.log(need_per_day / level)) / sigma)


def rank_games(games):
    """Return the ranked list of eligible game ids for one snapshot."""
    stats = {}
    for game in games:
        try:
            stats[game.get("id")] = _game_stats(game)
        except (TypeError, ValueError):
            continue

    # Week strength: how many established games are growing steadily,
    # and how fast is the platform as a whole drifting?
    strong = 0
    all_grows = []
    for game in games:
        st = stats.get(game.get("id"))
        if st is None or st["level"] < 150 or game.get("days_since_release", 0) < 7:
            continue
        all_grows.append(st["grow"])
        if game.get("visits", 0) < 25000 and 0.08 <= st["grow"] <= 0.28:
            strong += 1
    med_all = float(statistics.median(all_grows)) if all_grows else 0.0

    # A week with almost no steady growers and a falling platform is a
    # no-breakout week: an empty list is the only answer that scores.
    if strong <= _QUIET_STRONG and med_all < -0.015:
        return []

    scored = []
    for game in games:
        gid = game.get("id")
        st = stats.get(gid)
        if st is None or game.get("visits", 0) >= 25000:
            continue
        scored.append((_breakout_prob(st, strong, med_all), gid))
    # Highest probability first; id breaks ties so the order is fixed.
    scored.sort(key=lambda item: (-item[0], item[1]))

    ranked = [gid for prob, gid in scored if prob >= _PICK][:10]
    if strong >= _VIRAL_STRONG and len(ranked) < 10:
        # In a viral week the denominator is already ten deep, so
        # filling the list with the next-best candidates costs nothing
        # and can only add correct picks.
        have = set(ranked)
        for prob, gid in scored:
            if len(ranked) >= 10:
                break
            if gid not in have:
                ranked.append(gid)
    return ranked


def _find_paths(argv):
    """Work out the input and output paths.

    Accepts explicit paths on the command line, or a directory, or --
    the usual grading layout -- the single *.in file under /input,
    answered at /output/<id>.out.
    """
    args = [a for a in argv[1:] if not a.startswith("-")]
    if len(args) >= 2:
        return args[0], args[1]
    if len(args) == 1:
        path = args[0]
        if os.path.isdir(path):
            ins = sorted(f for f in os.listdir(path) if f.endswith(".in"))
            if ins:
                stem = ins[0][:-3]
                return os.path.join(path, ins[0]), "/output/" + stem + ".out"
            return path, "/output/out.out"
        stem = os.path.splitext(os.path.basename(path))[0]
        return path, "/output/" + stem + ".out"
    in_dir = "/input"
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    stem = ins[0][:-3]
    return os.path.join(in_dir, ins[0]), "/output/" + stem + ".out"


def main(argv):
    in_path, out_path = _find_paths(argv)
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        games = snap.get("games") or []
        ranked = rank_games(games)
    except Exception:
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    except Exception:
        pass
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
