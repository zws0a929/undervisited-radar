"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the next 30 days.

How it works, in brief.  Each game's 14 daily counts are cleaned of one-day
spikes (a day over 3x the median of the 3 days before it is replaced by that
baseline, along with its fading tail), but only over the days since release --
the zeros before a launch are not history, and letting them in would fake a
growth trend for brand-new games.  From the cleaned series we take a robust
weekly growth (log ratio of the second-half median to the first-half median)
and the log-linear slope of the last ten days.  A least-squares fit on the
twelve public practice snapshots maps those trend numbers, the current daily
level, the favourites share and the session length onto the log of the daily
visit rate over the following 30 days.  Two fits are kept: one for games with
at least five days of history, one (more cautious, wider spread) for fresh
launches of four days or fewer, which also leans on a launch-ramp feature
(first day to last day of the real history) and caps the level it trusts.
The breakout chance of a game is the normal tail: the probability that its
predicted rate reaches the daily rate it still needs to hit 100k.

Finally the whole week's mood is read off the median weekly growth of the
established eligible games.  In a week that cold, nothing breaks out, so the
answer is the empty list; a cold-but-not-frozen week gets a short list, a hot
week gets the full ten.  Names, creators, ids and dates carry no signal and
are never used.

Usage: the grader mounts one case at /input/<id>.in and expects the answer
at /output/<id>.out.  For local testing, pass the input and output paths:
    python3 main.py [input_path [output_path]]
With no arguments it scans /input for *.in files and writes the matching
/output/<id>.out for each.  Standard input is never read and nothing is
printed.  The program is fully deterministic: no randomness, no clock, no
dict-order dependence.  Only the standard library is used.
"""

import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
FORECAST_DAYS = 30
MAX_PICKS = 10

# Least-squares coefficients fitted on the twelve practice snapshots
# (log next-30-day daily rate as the target).
# Seasoned games (>= 5 days of history):
#   [intercept, weekly growth, slope x10, log recent level,
#    favourites share x10, session / 10, log days since release]
SEASONED_W = [-0.141, 0.463, 0.676, 0.989, 0.086, 0.086, 0.015]
SEASONED_SD = 0.552
# Fresh launches (<= 4 days of history):
#   [intercept, log capped level, favourites share x10, session / 10,
#    days of history, launch ramp]
FRESH_W = [0.483, 0.873, 0.393, 0.239, -0.077, 1.145]
FRESH_SD = 0.891
FRESH_LEVEL_CAP = 1000.0

# Week-mood cutoffs on the median weekly growth of established games.
MOOD_EMPTY_BELOW = -0.08
MOOD_SHORT_BELOW = -0.02
MOOD_FULL_ABOVE = 0.08
PICKS_SHORT = 2
PICKS_MID = 5


def median(values):
    """Median of a non-empty list of numbers (average of the middle two)."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def bound(value, low, high):
    return low if value < low else (high if value > high else value)


def de_spike(series):
    """Replace one-day spikes and their decaying tail with the baseline.

    A day counts as a spike when it tops three times the median of the
    three days before it.  The days after it are replaced too while they
    stay above 1.6x that baseline, since a spike fades over a few days
    rather than vanishing overnight.
    """
    out = list(series)
    for i in range(1, len(out)):
        base = median(out[max(0, i - 3):i])
        if base <= 0:
            continue
        if out[i] > 3.0 * base:
            out[i] = base
            j = i + 1
            while j < len(out) and out[j] > 1.6 * base:
                out[j] = base
                j += 1
    return out


def log_ratio(new, old):
    return math.log((new + 1.0) / (old + 1.0))


def summarise(game):
    """Feature summary for one eligible game, or None if it has no history."""
    raw = [float(v) for v in game.get("daily_visits") or []]
    if not raw:
        return None
    days_old = int(game.get("days_since_release") or 1)
    span = min(days_old, len(raw))
    if span <= 0:
        return None
    # Only the days since release are real history; earlier zeros are
    # simply days before the game existed.
    live = raw[len(raw) - span:]
    tidy = de_spike(live)
    m = len(tidy)
    half = m // 2
    first_half = median(tidy[:half]) if half else tidy[0]
    second_half = median(tidy[half:]) if half else tidy[-1]
    growth = log_ratio(second_half, first_half)
    # Log-linear slope over the last ten days.
    k = min(10, m)
    tail = tidy[m - k:]
    logs = [math.log(v + 1.0) for v in tail]
    centre = (k - 1) / 2.0
    mean_log = sum(logs) / k
    denom = sum((i - centre) ** 2 for i in range(k))
    slope = 0.0
    if denom:
        slope = sum((i - centre) * (logs[i] - mean_log)
                    for i in range(k)) / denom
    visits = int(game.get("visits") or 0)
    fav_share = 0.0
    if visits > 0:
        fav_share = float(game.get("favorites") or 0) / visits
    nonzero = [v for v in raw if v > 0]
    ramp = 0.0
    if len(nonzero) >= 2:
        ramp = bound(log_ratio(nonzero[-1], nonzero[0]), -2.0, 3.0)
    return {
        "id": game["id"],
        "visits": visits,
        "growth": growth,
        "slope": slope,
        "recent": median(tidy[-7:]),
        "recent3": median(tidy[-3:]),
        "last": tidy[-1],
        "fav": fav_share,
        "session": float(game.get("avg_session_min") or 0.0),
        "days_old": days_old,
        "span": span,
        "ramp": ramp,
        "needed": (TARGET - visits) / float(FORECAST_DAYS),
    }


def seasoned_vector(row):
    return [
        1.0,
        bound(row["growth"], -1.0, 2.0),
        bound(row["slope"], -0.1, 0.35) * 10.0,
        math.log(row["recent"] + 1.0),
        row["fav"] * 10.0,
        row["session"] / 10.0,
        math.log(row["days_old"] + 1.0),
    ]


def fresh_vector(row):
    level = row["recent3"] if row["recent3"] > 0 else row["last"]
    return [
        1.0,
        math.log(min(level, FRESH_LEVEL_CAP) + 1.0),
        row["fav"] * 10.0,
        row["session"] / 10.0,
        float(row["span"]),
        row["ramp"],
    ]


def dot(weights, vector):
    total = 0.0
    for w, x in zip(weights, vector):
        total += w * x
    return total


def normal_cdf(z):
    """P(Z <= z) for a standard normal Z.

    The breakout chance is this CDF evaluated at (mean - log need) / spread:
    if the predicted log daily rate is centred at `mean`, the chance the
    true rate clears the needed rate is the mass of the normal curve below
    that standardised gap.
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_chance(row):
    """Probability this game reaches 100k visits in the next 30 days."""
    if row["span"] >= 5:
        mean = dot(SEASONED_W, seasoned_vector(row))
        spread = SEASONED_SD
    else:
        mean = dot(FRESH_W, fresh_vector(row))
        spread = FRESH_SD
    need = row["needed"]
    if need <= 0:
        return 1.0
    return normal_cdf((mean - math.log(need)) / spread)


def week_mood(rows):
    """Median weekly growth of the established eligible games.

    Falls back to all eligible games when a snapshot has no established
    ones (the tiny worked example), and to zero when there are none at all.
    """
    established = [r["growth"] for r in rows if r["days_old"] > 30]
    if established:
        return median(established)
    if rows:
        return median([r["growth"] for r in rows])
    return 0.0


def pick_count(mood):
    if mood < MOOD_EMPTY_BELOW:
        return 0
    if mood > MOOD_FULL_ABOVE:
        return MAX_PICKS
    if mood < MOOD_SHORT_BELOW:
        return PICKS_SHORT
    return PICKS_MID


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    rows = []
    for game in games:
        if int(game.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        row = summarise(game)
        if row is not None:
            rows.append(row)
    if not rows:
        return []
    mood = week_mood(rows)
    limit = pick_count(mood)
    if limit <= 0:
        return []
    scored = [(breakout_chance(r), r["id"]) for r in rows]
    # Highest chance first; the id breaks ties so the order is stable
    # no matter how the input happened to be ordered.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:limit]]


def write_answer(path, ranked):
    text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    os.chmod(path, 0o644)


def run_case(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    write_answer(output_path, rank_snapshot(snapshot))


def discover_cases():
    """Default mode: every /input/*.in gets a matching /output/<id>.out."""
    in_dir = "/input"
    out_dir = "/output"
    cases = []
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return cases
    for name in names:
        if name.endswith(".in"):
            stem = name[:-3]
            cases.append((os.path.join(in_dir, name),
                          os.path.join(out_dir, stem + ".out")))
    return cases


def main(argv):
    if len(argv) >= 3:
        run_case(argv[1], argv[2])
    elif len(argv) == 2:
        base = os.path.basename(argv[1])
        stem = base[:-3] if base.endswith(".in") else base
        run_case(argv[1], os.path.join("/output", stem + ".out"))
    else:
        for input_path, output_path in discover_cases():
            run_case(input_path, output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
