"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from /input/<id>.in
and writes {"ranked": [ids]} to /output/<id>.out. A game breaks out when it has
under 25,000 visits now and reaches 100,000 within the next 30 days.

Method, in brief:
  * One-day spikes (and their decaying tails) are scrubbed out of each game's
    daily series first, so a single viral day cannot masquerade as growth.
  * Each game gets a trend (weekly log growth + log-linear slope over the
    recent days), a level (recent daily visits), a favourites share and a
    session length. A least-squares fit on the twelve public practice weeks
    maps those to the log of the next-30-days daily rate; the breakout
    probability is the normal tail P(rate >= the rate still needed for 100k).
  * Brand-new games (four or fewer days of history) get their own, warier
    fit: every launch looks steep, so the fit leans on launch level,
    favourites share, session length and the whole launch ramp instead.
  * The week itself is read off the platform: the median weekly growth of
    the old, established games. When the platform is falling hard, almost
    nothing breaks out, so the answer is the empty list; when it is surging,
    the list is filled to ten; in between, only the surest few are named.

Only the standard library is used. No network, no clock, no randomness:
the same input always produces the same bytes.
"""

import json
import math
import os
import sys

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
DAYS_AHEAD = 30
MAX_PICKS = 10

# Least-squares weights fitted on the twelve public practice snapshots
# (2,029 established games, 296 new games). Each row predicts the log of the
# next-30-days daily visit rate from [1, trend..., level..., ...].
VETERAN_W = [-0.1413746999145777, 0.46330549642573, 0.6757978119490824,
             0.9891747719605248, 0.0860179482894001, 0.08593871430526863,
             0.015472071194495793]
VETERAN_SPREAD = 0.5516061598756722
ROOKIE_W = [0.4830250738969017, 0.8729394873068633, 0.3925030132621881,
            0.23942973690862762, -0.07718598689375994, 1.1447485152744625]
ROOKIE_SPREAD = 0.8914577880788386

# Platform-mood cutoffs on the median weekly log growth of old games.
MOOD_EMPTY_BELOW = -0.08   # platform falling hard: name nobody
MOOD_QUIET_BELOW = -0.02   # quiet week: name only the surest three
MOOD_VIRAL_ABOVE = 0.08    # viral week: fill the list to ten


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _clamp(x, low, high):
    return low if x < low else high if x > high else x


def _scrub_spikes(series):
    """Replace one-day spikes and their tails with the local baseline.

    A day is a spike when it tops three times the median of the three days
    before it. The spike day and every following day still above 1.6x that
    baseline are replaced by the baseline itself.
    """
    out = [float(v) for v in series]
    n = len(out)
    for i in range(1, n):
        base = _median(out[max(0, i - 3):i])
        if base <= 0.0:
            continue
        if out[i] > 3.0 * base:
            out[i] = base
            j = i + 1
            while j < n and out[j] > 1.6 * base:
                out[j] = base
                j += 1
    return out


def _log_slope(series):
    """Slope of log(daily + 1) against day over the last ten days."""
    tail = series[-10:]
    k = len(tail)
    if k < 2:
        return 0.0
    xs = list(range(k))
    ys = [math.log(v + 1.0) for v in tail]
    mx = sum(xs) / k
    my = sum(ys) / k
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0.0:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(k)) / den


def _describe(game):
    """Turn one raw game record into the features the models consume.

    Only the days since release are used: the zeros before a game's release
    would otherwise fake a spectacular launch ramp.
    """
    daily = [float(v) for v in game.get("daily_visits") or []]
    age = int(game.get("days_since_release") or 1)
    if age < 1:
        age = 1
    span = min(age, len(daily))
    active = daily[len(daily) - span:] if span > 0 else daily
    scrubbed = _scrub_spikes(active)
    m = len(scrubbed)
    half = m // 2
    if half:
        early = _median(scrubbed[:half])
        late = _median(scrubbed[half:])
    elif m:
        early = scrubbed[0]
        late = scrubbed[-1]
    else:
        early = late = 0.0
    weekly = math.log((late + 1.0) / (early + 1.0))
    recent = _median(scrubbed[-7:]) if m else 0.0
    recent3 = _median(scrubbed[-3:]) if m else 0.0
    last = scrubbed[-1] if m else 0.0
    visits = int(game.get("visits") or 0)
    favourites = int(game.get("favorites") or 0)
    share = (favourites / visits) if visits > 0 else 0.0
    # Whole launch ramp, first active day to last, on the raw counts.
    nonzero = [v for v in active if v > 0.0]
    if len(nonzero) >= 2:
        ramp = math.log((nonzero[-1] + 1.0) / (nonzero[0] + 1.0))
    else:
        ramp = 0.0
    return {
        "id": str(game.get("id")),
        "visits": visits,
        "age": age,
        "span": span,
        "weekly": weekly,
        "slope": _log_slope(scrubbed),
        "recent": recent,
        "recent3": recent3,
        "last": last,
        "share": share,
        "session": float(game.get("avg_session_min") or 0.0),
        "ramp": ramp,
        "needed": (BREAKOUT_VISITS - visits) / float(DAYS_AHEAD),
    }


def _dot(weights, xs):
    return sum(w * x for w, x in zip(weights, xs))


def _veteran_mu(f):
    """Predicted log next-30-days daily rate for a game with real history."""
    xs = [1.0,
          _clamp(f["weekly"], -1.0, 2.0),
          _clamp(f["slope"], -0.1, 0.35) * 10.0,
          math.log(f["recent"] + 1.0),
          f["share"] * 10.0,
          f["session"] / 10.0,
          math.log(f["age"] + 1.0)]
    return _dot(VETERAN_W, xs)


def _rookie_mu(f):
    """Predicted log next-30-days daily rate for a launch (<= 4 days).

    Launch level is capped: a gigantic first day is usually a burst that
    fades, while a solid few-hundred-a-day launch with a rising ramp is the
    shape that keeps going.
    """
    level = f["recent3"] if f["recent3"] > 0.0 else f["last"]
    xs = [1.0,
          math.log(min(level, 1000.0) + 1.0),
          f["share"] * 10.0,
          f["session"] / 10.0,
          float(f["span"]),
          _clamp(f["ramp"], -2.0, 3.0)]
    return _dot(ROOKIE_W, xs)


def _breakout_prob(f):
    """P(the game's daily rate over the next 30 days clears its bar)."""
    if f["span"] <= 4:
        mu = _rookie_mu(f)
        spread = ROOKIE_SPREAD
    else:
        mu = _veteran_mu(f)
        spread = VETERAN_SPREAD
    need = math.log(max(f["needed"], 1.0))
    z = (mu - need) / spread
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _platform_mood(feats):
    """Median weekly log growth of the old games: how the week is going.

    Falls back to every eligible game when a snapshot has too few old ones
    (the tiny worked example has none).
    """
    old = [f["weekly"] for f in feats if f["age"] > 30]
    pool = old if len(old) >= 10 else [f["weekly"] for f in feats]
    return _median(pool)


def _rank(snapshot):
    """Return the ranked pick list for one snapshot dict."""
    games = snapshot.get("games") or []
    feats = []
    for game in games:
        try:
            visits = int(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_VISITS:
            continue
        try:
            feats.append(_describe(game))
        except (TypeError, ValueError, AttributeError):
            # A malformed record must not sink the whole snapshot.
            continue
    if not feats:
        return []
    mood = _platform_mood(feats)
    if mood < MOOD_EMPTY_BELOW:
        return []
    if mood > MOOD_VIRAL_ABOVE:
        limit = MAX_PICKS
    elif mood < MOOD_QUIET_BELOW:
        limit = 3
    else:
        limit = 5
    scored = [(_breakout_prob(f), f["id"]) for f in feats]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:limit]]


def _write_answer(path, picks):
    """Write the answer with a plain open() and mode 0644, never touching
    anything else in the output directory."""
    text = json.dumps({"ranked": picks}) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, 0o644)


def _answer_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    _write_answer(out_path, _rank(snapshot))


def main(argv):
    if len(argv) >= 3:
        _answer_file(argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        _answer_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
