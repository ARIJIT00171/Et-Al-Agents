"""Layer 2 — Signal extraction.

Wires up the 13 observation fields our agent was ignoring. Every function
either:
  - Returns a derived value from a single observation, OR
  - Mutates the per-game state dict in place to record a rolling history.

Designed to be cheap and idempotent: calling update_signals() twice on the
same observation is safe.

Field reference (from AGENT_CONTRACT.md):
  service_summary.dishes_unavailable_at  → dict {dish: hour}
  service_summary.kitchen_bottleneck_hours → list of hours
  service_summary.hourly_covers → 12-element vector (11:00–22:00)
  service_summary.substitution_count → int
  service_summary.table_utilization_peak → float [0, 1]
  delivery_history → list of {supplier, ingredient, ordered_kg, delivered_kg, ...}
  recent_reviews → list of {stars, day_of_visit, day_posted}
  customer_trend → "Declining" | "Stable" | "Growing"
  alerts → list of strings (free text)
  weather_forecast → list of 3 weather strings (accuracy 85/70/55%)
  cost_breakdown → dict {staff, fixed, marketing, waste}
  reputation_band → "Poor" | "Fair" | "Good" | "Very Good" | "Excellent"
"""

from __future__ import annotations

import re

# Service-hour constants. Game runs 11:00–22:00 = 11 distinct hours.
SERVICE_OPEN = 11
SERVICE_CLOSE = 22
TOTAL_SERVICE_HOURS = SERVICE_CLOSE - SERVICE_OPEN  # 11


# ---------------------------------------------------------------------------
# Helpers (self-contained so this module has no internal dependencies)
# ---------------------------------------------------------------------------

def _g(obs, *keys, default=None):
    cur = obs
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur if cur is not None else default


def _as_num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


# ---------------------------------------------------------------------------
# S1: dishes_unavailable_at  → per-dish lost service hours
# ---------------------------------------------------------------------------

def extract_dishes_unavailable(obs):
    """Return list of (dish, stockout_hour, lost_hours).

    lost_hours = SERVICE_CLOSE - stockout_hour, clamped to [0, TOTAL_SERVICE_HOURS].
    Earlier stockouts cost more revenue.
    """
    du = _g(obs, "service_summary", "dishes_unavailable_at", default={}) or {}
    out = []
    if not isinstance(du, dict):
        return out
    for dish, hour in du.items():
        h = int(_as_num(hour, default=SERVICE_CLOSE))
        lost = max(0, min(TOTAL_SERVICE_HOURS, SERVICE_CLOSE - h))
        out.append((dish, h, lost))
    return out


def safety_bump_for_outage(lost_hours):
    """Convert lost hours → ingredient safety-multiplier delta.

    Max bump capped at +0.50 (i.e., 50% extra safety stock) for an all-day
    stockout (lost_hours = 11). Linear in lost_hours.
    """
    if lost_hours <= 0:
        return 0.0
    return min(0.50, 0.05 * lost_hours)


# ---------------------------------------------------------------------------
# S2: kitchen_bottleneck_hours  → staff signal
# ---------------------------------------------------------------------------

def extract_kitchen_bottleneck(obs):
    """Count of hours kitchen was the bottleneck yesterday."""
    bn = _g(obs, "service_summary", "kitchen_bottleneck_hours", default=[])
    if isinstance(bn, list):
        return len(bn)
    return int(_as_num(bn))


# ---------------------------------------------------------------------------
# S3: hourly_covers  → demand-shape vector
# ---------------------------------------------------------------------------

def extract_hourly_covers(obs):
    vec = _g(obs, "service_summary", "hourly_covers", default=[]) or []
    return [int(_as_num(v)) for v in vec[:TOTAL_SERVICE_HOURS]]


def peak_hour(hourly_covers):
    """Returns the absolute hour (e.g. 19 = 19:00) with most covers."""
    if not hourly_covers:
        return None
    idx = max(range(len(hourly_covers)), key=lambda i: hourly_covers[i])
    return SERVICE_OPEN + idx


# ---------------------------------------------------------------------------
# S4: substitution_count  → near-stockout signal
# ---------------------------------------------------------------------------

def extract_substitution_count(obs):
    return int(_as_num(_g(obs, "service_summary", "substitution_count")))


# ---------------------------------------------------------------------------
# S5: table_utilization_peak  → capacity vs demand bound
# ---------------------------------------------------------------------------

def extract_table_utilization_peak(obs):
    return float(_as_num(_g(obs, "service_summary", "table_utilization_peak")))


def is_capacity_bound(util, walkout_band):
    """True if we were physically maxed out yesterday."""
    return util >= 0.95 and walkout_band in ("Some", "Many")


def is_demand_bound(util, walkout_band):
    """True if customers were thin yesterday (not us, them)."""
    return util < 0.5 and walkout_band == "None"


# ---------------------------------------------------------------------------
# S6: delivery_history  → Bayesian supplier reliability (Beta distribution)
# ---------------------------------------------------------------------------

def update_supplier_reliability(state, obs):
    """Recompute supplier reliability posteriors from delivery_history.

    Each kg delivered = α success, each kg short = β failure. Posterior mean
    α / (α+β) approaches the empirical delivery ratio.

    Note: delivery_history is a bounded rolling window (last 14d per README).
    To preserve cross-game priors loaded on day 1, we add to the existing
    α/β rather than overwriting.
    """
    rel = state.setdefault("supplier_reliability", {})
    history = _as_list(_g(obs, "delivery_history", default=[]))

    # Build per-supplier current-history totals (kg).
    current = {}
    for entry in history:
        if not isinstance(entry, dict):
            continue
        sup = entry.get("supplier")
        if not sup:
            continue
        ordered = _as_num(entry.get("ordered_kg"))
        delivered = _as_num(entry.get("delivered_kg"))
        bucket = current.setdefault(sup, {"alpha": 0.0, "beta": 0.0})
        bucket["alpha"] += delivered
        bucket["beta"] += max(0.0, ordered - delivered)

    # Update state: blend prior with current observation snapshot.
    # We track a per-game "history_snapshot" so we don't double-count: every
    # turn we subtract the previous snapshot and add the new one.
    snapshots = state.setdefault("_supplier_history_snapshot", {})
    for sup, cur_ab in current.items():
        prior = rel.setdefault(sup, {"alpha": 1.0, "beta": 1.0,
                                     "posterior_mean": 0.5, "n_samples": 0})
        prev_snap = snapshots.get(sup, {"alpha": 0.0, "beta": 0.0})
        delta_a = cur_ab["alpha"] - prev_snap["alpha"]
        delta_b = cur_ab["beta"] - prev_snap["beta"]
        prior["alpha"] = max(1.0, prior.get("alpha", 1.0) + delta_a)
        prior["beta"] = max(1.0, prior.get("beta", 1.0) + delta_b)
        a, b = prior["alpha"], prior["beta"]
        prior["posterior_mean"] = a / (a + b) if (a + b) > 0 else 0.5
        prior["n_samples"] = round(a + b - 2, 1)
        snapshots[sup] = {"alpha": cur_ab["alpha"], "beta": cur_ab["beta"]}

    state["_supplier_history_snapshot"] = snapshots
    return rel


def supplier_reliable(state, supplier_name, threshold=0.85):
    """True if posterior mean reliability ≥ threshold (or unknown supplier)."""
    rel = state.get("supplier_reliability", {}).get(supplier_name)
    if not rel:
        return True
    return _as_num(rel.get("posterior_mean"), 1.0) >= threshold


def supplier_score(state, supplier_name):
    """Posterior reliability ∈ [0, 1], with 0.95 default if no data."""
    rel = state.get("supplier_reliability", {}).get(supplier_name)
    if not rel:
        return 0.95
    return _as_num(rel.get("posterior_mean"), 0.95)


# ---------------------------------------------------------------------------
# S7: recent_reviews  → leading reputation indicator
# ---------------------------------------------------------------------------

def update_reviews_log(state, obs):
    """Maintain dedupe log of reviews + a rolling 8-review star average."""
    reviews = _as_list(_g(obs, "recent_reviews", default=[]))
    log = state.setdefault("reviews_log", [])
    seen = {(r.get("day_posted"), r.get("day_of_visit")) for r in log
            if isinstance(r, dict)}
    for r in reviews:
        if not isinstance(r, dict):
            continue
        key = (r.get("day_posted"), r.get("day_of_visit"))
        if key in seen:
            continue
        log.append({
            "day_posted": r.get("day_posted"),
            "day_of_visit": r.get("day_of_visit"),
            "stars": _as_num(r.get("stars")),
        })
        seen.add(key)
    state["reviews_log"] = log[-50:]

    if log:
        sorted_log = sorted(
            (r for r in log if isinstance(r.get("day_posted"), (int, float))),
            key=lambda r: r["day_posted"],
            reverse=True,
        )
        recent = sorted_log[:8]
        if recent:
            state["reviews_rolling_avg"] = round(
                sum(_as_num(r.get("stars")) for r in recent) / len(recent), 2
            )
    return state.get("reviews_rolling_avg")


def reviews_warning(state, threshold=3.8):
    """True if 8-review rolling average is below threshold (trouble incoming)."""
    avg = state.get("reviews_rolling_avg")
    return avg is not None and avg < threshold


# ---------------------------------------------------------------------------
# S8: customer_trend  → recovery-mode trigger
# ---------------------------------------------------------------------------

def update_customer_trend(state, obs):
    trend = _g(obs, "customer_trend", default="Stable")
    log = state.setdefault("customer_trend_log", [])
    log.append(trend)
    state["customer_trend_log"] = log[-10:]
    return trend


def in_decline(state, consecutive=2):
    """True if the last `consecutive` trend readings are all 'Declining'."""
    log = state.get("customer_trend_log", [])
    if len(log) < consecutive:
        return False
    return all(t == "Declining" for t in log[-consecutive:])


# ---------------------------------------------------------------------------
# S9: alerts  →  scenario_flags  (keyword-driven, no hardcoded scenario names)
# ---------------------------------------------------------------------------

ALERT_PATTERNS = {
    "supply_warning": re.compile(
        r"\b(outage|disruption|shortage|halt|interrupt|delay|unavailable|out of stock)\b",
        re.IGNORECASE,
    ),
    "capacity_constrained": re.compile(
        r"\b(renovation|capacity|reduced|construction|closed|under repair|fewer tables?)\b",
        re.IGNORECASE,
    ),
    "demand_surge": re.compile(
        r"\b(surge|tourist|crowd|festival|peak|increased demand|holiday|busy week)\b",
        re.IGNORECASE,
    ),
    "cost_inflation": re.compile(
        r"\b(inflation|price[s]?\s+(rising|up|increase|higher)|cost[s]?\s+(rising|up|increase|higher))\b",
        re.IGNORECASE,
    ),
    "weather_warning": re.compile(
        r"\b(storm|severe weather|hurricane|heatwave|snow|flood)\b",
        re.IGNORECASE,
    ),
}

# Flags expire if not refreshed for this many days (sticky but not permanent).
FLAG_TTL_DAYS = 5


def parse_alerts_to_flags(state, obs):
    """Scan today's alerts; set/refresh scenario flags. No hardcoded scenario."""
    alerts = _as_list(_g(obs, "alerts", default=[]))
    flags = state.setdefault("scenario_flags", {})
    seen = state.setdefault("alerts_seen", [])
    today = int(_as_num(_g(obs, "day"), default=state.get("current_day", 1)))

    for alert_text in alerts:
        if not isinstance(alert_text, str):
            continue
        if alert_text not in seen:
            seen.append(alert_text)
        for flag_name, pattern in ALERT_PATTERNS.items():
            if pattern.search(alert_text):
                flags[flag_name] = {
                    "active": True,
                    "last_seen_day": today,
                    "evidence": alert_text[:200],
                }

    # TTL expiry: deactivate flags not refreshed within FLAG_TTL_DAYS.
    for name, val in list(flags.items()):
        if not isinstance(val, dict):
            continue
        last = int(_as_num(val.get("last_seen_day"), 0))
        if today - last > FLAG_TTL_DAYS:
            val["active"] = False

    state["alerts_seen"] = seen[-50:]
    return flags


def active_flags(state):
    """List of currently-active scenario flag names."""
    return [
        name for name, v in (state.get("scenario_flags") or {}).items()
        if isinstance(v, dict) and v.get("active")
    ]


def flag_active(state, name):
    v = (state.get("scenario_flags") or {}).get(name)
    return bool(v and v.get("active"))


# ---------------------------------------------------------------------------
# S10: weather_forecast accuracy decay
# ---------------------------------------------------------------------------

# AGENT_CONTRACT.md: forecast accuracy decays 85% / 70% / 55% for days +1/+2/+3.
# We use these as confidence weights; beyond day+3 we assume neutral demand.
FORECAST_WEIGHTS = [1.00, 0.85, 0.70, 0.55, 0.50, 0.50, 0.50]


def forecast_weights(n):
    """List of `n` weights, decaying per FORECAST_WEIGHTS, floor 0.50."""
    return [FORECAST_WEIGHTS[min(i, len(FORECAST_WEIGHTS) - 1)] for i in range(n)]


# Base demand multipliers by weather. Pulled toward 1.0 by confidence weight.
WEATHER_MULT = {"sunny": 1.04, "cloudy": 1.00, "rainy": 0.88, "stormy": 0.75}


def weather_demand_multiplier(weather, confidence_weight=1.0):
    """Weather → demand multiplier, blended toward 1.0 by confidence."""
    raw = WEATHER_MULT.get(weather, 1.0)
    return 1.0 + (raw - 1.0) * confidence_weight


# ---------------------------------------------------------------------------
# S11: cost_breakdown trajectory
# ---------------------------------------------------------------------------

def update_cost_breakdown(state, obs):
    cb = _g(obs, "cost_breakdown", default={}) or {}
    log = state.setdefault("cost_breakdown_log", [])
    log.append({
        "day": int(_as_num(state.get("current_day"), 0)) - 1,
        "staff": _as_num(cb.get("staff")),
        "fixed": _as_num(cb.get("fixed")),
        "marketing": _as_num(cb.get("marketing")),
        "waste": _as_num(cb.get("waste")),
    })
    state["cost_breakdown_log"] = log[-30:]
    return cb


def avg_daily_cost(state, window=7):
    """Mean total daily cost over the last `window` days. Useful for runway."""
    log = state.get("cost_breakdown_log", [])
    if not log:
        return 1500.0  # rough default
    recent = log[-window:]
    return sum(
        _as_num(d.get("staff")) + _as_num(d.get("fixed"))
        + _as_num(d.get("marketing")) + _as_num(d.get("waste"))
        for d in recent
    ) / len(recent)


# ---------------------------------------------------------------------------
# Reputation trajectory + degradation detection
# ---------------------------------------------------------------------------

REP_RANK = {"Poor": 0, "Fair": 1, "Good": 2, "Very Good": 3, "Excellent": 4}


def update_reputation(state, obs):
    rep = _g(obs, "reputation_band", default="Good")
    log = state.setdefault("reputation_trajectory", [])
    log.append(rep)
    state["reputation_trajectory"] = log[-30:]
    return rep


def reputation_degraded(state):
    """True if today's reputation is worse than the best of the last 5 days."""
    log = state.get("reputation_trajectory", [])
    if len(log) < 2:
        return False
    cur = REP_RANK.get(log[-1], 2)
    history = log[-6:-1] or log[:-1]
    prev_max = max((REP_RANK.get(r, 2) for r in history), default=cur)
    return cur < prev_max


# ---------------------------------------------------------------------------
# Stockout signal (full-day stockouts inferred from covers + revenue)
# ---------------------------------------------------------------------------

def record_stockout_if_any(state, obs):
    """If yesterday had ~0 covers/revenue but the game is past day 1, mark a
    full-day stockout. This complements dishes_unavailable_at (which catches
    partial stockouts)."""
    day = int(_as_num(_g(obs, "day"), default=state.get("current_day", 1)))
    if day <= 1:
        return False
    covers = _as_num(_g(obs, "service_summary", "total_covers"))
    revenue = _as_num(_g(obs, "yesterday_revenue"))
    if covers <= 5 and revenue <= 50:
        yest_dow = _yesterday_dow(_g(obs, "day_of_week"))
        if yest_dow:
            state.setdefault("stockout_days", []).append(yest_dow)
            state["stockout_days"] = state["stockout_days"][-30:]
        return True
    return False


_DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
              "Friday", "Saturday", "Sunday"]


def _yesterday_dow(today_dow):
    if today_dow not in _DOW_ORDER:
        return None
    idx = _DOW_ORDER.index(today_dow)
    return _DOW_ORDER[(idx - 1) % 7]


# ---------------------------------------------------------------------------
# Per-dish ingredient safety bump (drives Layer 3 reorder)
# ---------------------------------------------------------------------------

def update_ingredient_safety_bumps(state, obs):
    """For each dish that ran out yesterday, find its ingredients (from
    menu_book) and accumulate a safety-stock multiplier delta. These decay
    by 50% per day so old outages don't dominate forever."""
    bumps = state.setdefault("ingredient_safety_bump", {})

    # Decay existing bumps
    for ing in list(bumps.keys()):
        bumps[ing] = round(bumps[ing] * 0.5, 4)
        if bumps[ing] < 0.01:
            bumps.pop(ing, None)

    outages = extract_dishes_unavailable(obs)
    if not outages:
        return bumps

    menu = _as_list(_g(obs, "menu_book", default=[]))
    dish_to_ings = {}
    for m in menu:
        if not isinstance(m, dict):
            continue
        ings = []
        for ing in _as_list(m.get("ingredients")):
            if isinstance(ing, dict) and ing.get("ingredient"):
                ings.append(ing["ingredient"])
        dish_to_ings[m.get("name")] = ings

    for dish, hour, lost in outages:
        bump = safety_bump_for_outage(lost)
        for ing in dish_to_ings.get(dish, []):
            bumps[ing] = round(bumps.get(ing, 0.0) + bump, 4)

    state["ingredient_safety_bump"] = bumps
    return bumps


# ---------------------------------------------------------------------------
# Consolidated entry point
# ---------------------------------------------------------------------------

def update_signals(state, obs):
    """Run every Layer-2 extractor against today's observation.

    Updates state in place. Idempotent enough that double-calling won't crash,
    but rolling logs may get duplicate entries — call exactly once per turn.
    """
    state["current_day"] = int(_as_num(_g(obs, "day"),
                                       default=state.get("current_day", 1)))

    # Weather history
    weather = _g(obs, "weather_today")
    if weather:
        wh = state.setdefault("weather_history", [])
        wh.append(weather)
        state["weather_history"] = wh[-30:]

    yesterday = state["current_day"] - 1

    # S1 + ingredient safety bumps
    outages = extract_dishes_unavailable(obs)
    if outages:
        log = state.setdefault("dishes_unavailable_log", [])
        for dish, hour, lost in outages:
            log.append({"day": yesterday, "dish": dish,
                        "hour": hour, "lost_hours": lost})
        state["dishes_unavailable_log"] = log[-30:]
    update_ingredient_safety_bumps(state, obs)

    # S2: kitchen bottleneck
    bn = extract_kitchen_bottleneck(obs)
    if bn > 0:
        log = state.setdefault("kitchen_bottleneck_log", [])
        log.append({"day": yesterday, "hours": bn})
        state["kitchen_bottleneck_log"] = log[-30:]

    # S3: hourly covers
    hc = extract_hourly_covers(obs)
    if hc:
        log = state.setdefault("hourly_covers_log", [])
        log.append({"day": yesterday, "vec": hc})
        state["hourly_covers_log"] = log[-7:]

    # S4: substitutions
    sub = extract_substitution_count(obs)
    log = state.setdefault("substitution_log", [])
    log.append({"day": yesterday, "count": sub})
    state["substitution_log"] = log[-14:]

    # S5: utilization
    util = extract_table_utilization_peak(obs)
    log = state.setdefault("table_utilization_log", [])
    log.append({"day": yesterday, "peak": util})
    state["table_utilization_log"] = log[-14:]

    # S6: supplier reliability
    update_supplier_reliability(state, obs)

    # S7: reviews
    update_reviews_log(state, obs)

    # S8: customer trend
    update_customer_trend(state, obs)

    # S9: alerts → scenario flags
    parse_alerts_to_flags(state, obs)

    # S11: cost breakdown
    update_cost_breakdown(state, obs)

    # Reputation
    update_reputation(state, obs)

    # Stockout (full-day, inferred)
    record_stockout_if_any(state, obs)

    return state


# ---------------------------------------------------------------------------
# Compact diagnostic summary (for LLM prompt or log printing)
# ---------------------------------------------------------------------------

def signal_digest(state):
    """Returns a multi-line string summarizing current signal state.
    Designed to fit in ~600 tokens for LLM context."""
    lines = []

    flags = active_flags(state)
    if flags:
        lines.append(f"SCENARIO FLAGS ACTIVE: {', '.join(flags)}")

    if state.get("reviews_rolling_avg") is not None:
        lines.append(f"Reviews 8-roll avg: {state['reviews_rolling_avg']}/5")

    cust_log = state.get("customer_trend_log", [])
    if cust_log:
        lines.append(f"Customer trend last 5d: {' '.join(cust_log[-5:])}")

    rep_log = state.get("reputation_trajectory", [])
    if rep_log:
        lines.append(f"Reputation last 5d: {' '.join(rep_log[-5:])}")
        if reputation_degraded(state):
            lines.append("  ⚠ reputation degraded vs recent peak")

    bn_log = state.get("kitchen_bottleneck_log", [])
    if bn_log:
        recent_bn = bn_log[-3:]
        lines.append("Kitchen bottlenecks recent: " +
                     ", ".join(f"d{b['day']}={b['hours']}h" for b in recent_bn))

    util_log = state.get("table_utilization_log", [])
    if util_log:
        last = util_log[-1]
        lines.append(f"Yesterday util peak: {last['peak']:.0%}")

    outages = state.get("dishes_unavailable_log", [])
    if outages:
        recent = outages[-3:]
        lines.append("Recent stockouts: " +
                     ", ".join(f"{o['dish']}@h{o['hour']}(lost {o['lost_hours']}h)"
                               for o in recent))

    bumps = state.get("ingredient_safety_bump", {})
    if bumps:
        top = sorted(bumps.items(), key=lambda kv: -kv[1])[:5]
        lines.append("Safety bumps: " +
                     ", ".join(f"{ing}+{b:.2f}" for ing, b in top))

    rel = state.get("supplier_reliability", {})
    if rel:
        flaky = sorted(
            ((sup, v) for sup, v in rel.items() if isinstance(v, dict)),
            key=lambda kv: _as_num(kv[1].get("posterior_mean"), 1.0),
        )[:3]
        if flaky and _as_num(flaky[0][1].get("posterior_mean"), 1.0) < 0.95:
            lines.append("Supplier reliability (lowest 3): " + ", ".join(
                f"{sup}={_as_num(v.get('posterior_mean'),1.0):.0%}"
                f"(n={int(_as_num(v.get('n_samples'),0))})"
                for sup, v in flaky
            ))

    stockouts = state.get("stockout_days", [])
    if stockouts:
        lines.append(f"Prior full-day stockouts on: {', '.join(stockouts[-5:])}")

    return "\n".join(lines)
