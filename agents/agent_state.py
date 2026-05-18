"""Layer 1 — Persistence.

File-backed memory for the agent. Eliminates the module-level _state leak
that contaminated state between games in seed/scenario eval loops.

Layout:
    logs/
      priors/                   cross-game knowledge, append-only
        dow_covers_by_fingerprint.json
        supplier_reliability.json
        dish_demand_share.json
        alert_lexicon.json
        scenario_strategies.json
      games/
        <game_id>/
          meta.json             {scenario, seed, team, start_time, fingerprint}
          state.json            current within-game state (rewritten each day)
          day_NN.json           full obs + actions for day NN
          decisions.jsonl       audit trail, one decision per line
          summary.json          written at game end

Public API:
    get_or_create_game(obs, day, scenario=None, seed=None, team_name=None)
        -> (game_id, game_dir, state)
        Detects new-game boundary, loads/inits state, seeds from priors on day 1.

    persist_day(game_dir, state, day, obs, rule_actions, llm_actions, final_actions)
        Writes state.json, day_NN.json, and appends decisions.jsonl.

    finalize_game(score_data)
        Writes summary.json and merges into priors. Resets in-process registry.

    load_priors() / save_priors(priors)
        Direct access to the priors dict if needed.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

LOGS_DIR = Path(os.environ.get("AGENT_LOGS_DIR", "logs"))
GAMES_DIR = LOGS_DIR / "games"
PRIORS_DIR = LOGS_DIR / "priors"

_PRIOR_FILES = (
    "dow_covers_by_fingerprint",
    "supplier_reliability",
    "dish_demand_share",
    "alert_lexicon",
    "scenario_strategies",
)

# In-process registry — one active game at a time per Python process
_REGISTRY = {
    "game_id": None,
    "game_dir": None,
    "state": None,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ensure_dirs():
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    PRIORS_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write(path: Path, payload: str) -> None:
    """Write to a temp file then rename. Avoids half-written JSON on crash."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        print(f"[atomic_write {path.name}] {e}")
        # try non-atomic as fallback
        try:
            path.write_text(payload, encoding="utf-8")
        except OSError as e2:
            print(f"[fallback write {path.name}] {e2}")


# ---------------------------------------------------------------------------
# Game fingerprinting & ID
# ---------------------------------------------------------------------------

def fingerprint(obs: dict) -> str:
    """Stable hash of starting state.

    Designed so the same (scenario, seed) produces the same fingerprint,
    allowing cross-game priors keyed by fingerprint."""
    inv = sorted(
        (item.get("ingredient", ""), round(_as_num(item.get("total_kg")), 1))
        for item in (obs.get("inventory") or [])
    )
    cash = round(_as_num(obs.get("cash")), 0)
    alerts = tuple(sorted(str(a) for a in (obs.get("alerts") or [])))
    weather = obs.get("weather_today", "")
    payload = json.dumps(
        {"inv": inv, "cash": cash, "alerts": alerts, "weather": weather},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def make_game_id(obs: dict) -> str:
    """Game ID = first 8 chars of fingerprint + timestamp.

    Different runs of the same (scenario, seed) get different IDs (so logs
    don't overwrite), but the fingerprint prefix lets us group/cluster runs."""
    fp = fingerprint(obs)
    ts = int(time.time() * 1000) % 10_000_000_000  # ms truncated for shorter ID
    return f"{fp[:8]}_{ts}"


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

def init_state(obs: dict, game_id: str) -> dict:
    """Fresh per-game state. Mirrors the schema described in the final plan."""
    return {
        "game_id": game_id,
        "scenario_fingerprint": fingerprint(obs),
        "current_day": int(_as_num(obs.get("day"), default=1)),
        "starting_cash": _as_num(obs.get("cash"), 15000),

        # Day-by-day rolling stats (existing fields preserved)
        "covers_by_dow": {},          # {DOW: [covers, ...]}
        "dish_sales": {},             # {dish: [counts last 7d, ...]}
        "history_log": [],            # human-readable per-day strings
        "stockout_days": [],          # list of DOWs that had stockouts

        # Layer 2 signals
        "kitchen_bottleneck_log": [],   # [{day, hours}]
        "hourly_covers_log": [],        # [{day, vec}]
        "table_utilization_log": [],    # [{day, peak}]
        "substitution_log": [],         # [{day, count}]
        "dishes_unavailable_log": [],   # [{day, dish, hour, lost_hours}]
        "ingredient_safety_bump": {},   # {ingredient: multiplier_delta}

        "supplier_reliability": {},     # {supplier: {alpha, beta, posterior_mean, n_samples}}

        "reviews_log": [],              # [{day_posted, day_of_visit, stars}]
        "reviews_rolling_avg": None,

        "customer_trend_log": [],       # last N "Declining"/"Stable"/"Growing"
        "in_recovery_mode_until": None,

        "reputation_trajectory": [],    # last N reputation bands

        "scenario_flags": {},           # {flag_name: {active, last_seen_day, evidence}}
        "alerts_seen": [],              # unique alert texts encountered

        "weather_history": [],          # last N weather observations

        "cost_breakdown_log": [],       # [{day, staff, fixed, marketing, waste}]

        # Forward planning / self-calibration (Layer 4 will populate)
        "predictions_vs_actuals": [],
        "llm_notes": "",
        "llm_plan_for_today": None,

        # Learned DOW-level rules (Layer 3 will populate)
        "dow_staff_floor": {},
        "dow_marketing_budget": {},
    }


# ---------------------------------------------------------------------------
# State I/O
# ---------------------------------------------------------------------------

def read_state(game_dir: Path) -> dict | None:
    path = game_dir / "state.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"[state read] {e}")
        return None


def write_state(game_dir: Path, state: dict) -> None:
    _atomic_write(
        game_dir / "state.json",
        json.dumps(state, indent=2, default=str),
    )


def write_meta(
    game_dir: Path,
    obs: dict,
    game_id: str,
    scenario: str | None = None,
    seed: int | None = None,
    team_name: str | None = None,
) -> None:
    meta = {
        "game_id": game_id,
        "scenario": scenario,
        "seed": seed,
        "team_name": team_name,
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenario_fingerprint": fingerprint(obs),
        "starting_cash": _as_num(obs.get("cash"), 15000),
        "starting_alerts": obs.get("alerts") or [],
    }
    _atomic_write(game_dir / "meta.json", json.dumps(meta, indent=2))


def write_day_log(
    game_dir: Path,
    day: int,
    obs: dict,
    rule_actions: list,
    llm_actions: list,
    final_actions: list,
) -> None:
    payload = {
        "day": day,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observation": obs,
        "rule_actions": rule_actions,
        "llm_actions": llm_actions,
        "final_actions": final_actions,
    }
    _atomic_write(
        game_dir / f"day_{day:02d}.json",
        json.dumps(payload, indent=2, default=str),
    )


def append_decision(game_dir: Path, record: dict) -> None:
    record = {**record, "timestamp": time.time()}
    try:
        with (game_dir / "decisions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError as e:
        print(f"[decision log] {e}")


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def load_priors() -> dict:
    _ensure_dirs()
    out = {name: ({} if name != "scenario_strategies" else []) for name in _PRIOR_FILES}
    for name in _PRIOR_FILES:
        path = PRIORS_DIR / f"{name}.json"
        if path.exists():
            try:
                out[name] = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                print(f"[prior read {name}] {e}")
    return out


def save_priors(priors: dict) -> None:
    _ensure_dirs()
    for name in _PRIOR_FILES:
        if name not in priors:
            continue
        _atomic_write(
            PRIORS_DIR / f"{name}.json",
            json.dumps(priors[name], indent=2, default=str),
        )


def update_priors_from_summary(summary: dict) -> dict:
    """Merge a finished game's summary into running priors. Append-only."""
    priors = load_priors()

    fp = (summary.get("scenario_fingerprint") or "unknown")[:8]

    # 1) DOW covers per fingerprint
    by_fp = priors.setdefault("dow_covers_by_fingerprint", {})
    dow_priors = by_fp.setdefault(fp, {})
    for dow, covers_list in (summary.get("dow_covers_observed") or {}).items():
        existing = dow_priors.setdefault(dow, [])
        if isinstance(covers_list, list):
            existing.extend(covers_list)
        dow_priors[dow] = existing[-30:]  # keep last 30 samples per DOW

    # 2) Supplier reliability (Bayesian merge across games)
    rel = priors.setdefault("supplier_reliability", {})
    for supplier, ab in (summary.get("supplier_reliability_final") or {}).items():
        prior = rel.setdefault(supplier, {"alpha": 1.0, "beta": 1.0})
        a = prior.get("alpha", 1.0) + _as_num(ab.get("alpha"), 0)
        b = prior.get("beta", 1.0) + _as_num(ab.get("beta"), 0)
        prior["alpha"] = a
        prior["beta"] = b
        prior["posterior_mean"] = a / (a + b) if (a + b) > 0 else 0.5
        prior["n_samples"] = max(0, a + b - 2)

    # 3) Dish demand share
    dish_share = priors.setdefault("dish_demand_share", {})
    dish_sales = summary.get("dish_sales_final") or {}
    total = 0.0
    for v in dish_sales.values():
        total += sum(v) if isinstance(v, list) else _as_num(v)
    if total > 0:
        for dish, sales in dish_sales.items():
            s = sum(sales) if isinstance(sales, list) else _as_num(sales)
            share = s / total
            arr = dish_share.setdefault(dish, [])
            arr.append(round(share, 4))
            dish_share[dish] = arr[-20:]

    # 4) Scenario strategy postmortems
    strategies = priors.setdefault("scenario_strategies", [])
    strategies.append({
        "fingerprint": fp,
        "final_score": summary.get("final_score"),
        "scenario_flags": list((summary.get("scenario_flags") or {}).keys()),
        "alerts_seen_count": len(summary.get("alerts_seen") or []),
        "stockout_count": len(summary.get("stockout_days") or []),
        "timestamp": time.time(),
    })
    priors["scenario_strategies"] = strategies[-200:]

    # 5) Alert lexicon — keywords from any alert seen this game.
    # Layer 2's parser produces structured flags; we just keep raw alert text
    # frequency here for offline analysis.
    lexicon = priors.setdefault("alert_lexicon", {})
    for alert in summary.get("alerts_seen") or []:
        if isinstance(alert, str):
            key = alert.strip().lower()[:120]
            lexicon[key] = int(_as_num(lexicon.get(key), 0)) + 1
    priors["alert_lexicon"] = lexicon

    save_priors(priors)
    return priors


def seed_state_from_priors(state: dict, obs: dict) -> dict:
    """On day 1 of a new game, seed state with cross-game priors."""
    priors = load_priors()
    fp = fingerprint(obs)[:8]

    # DOW covers from matching fingerprint (most recent 8 samples per DOW)
    by_fp = priors.get("dow_covers_by_fingerprint", {}) or {}
    dow_prior = by_fp.get(fp, {})
    for dow, covers_list in dow_prior.items():
        if covers_list and not state["covers_by_dow"].get(dow):
            state["covers_by_dow"][dow] = list(covers_list[-8:])

    # Supplier reliability (heavily discounted because conditions change)
    rel_prior = priors.get("supplier_reliability", {}) or {}
    for supplier, ab in rel_prior.items():
        if supplier in state["supplier_reliability"]:
            continue
        a = max(1.0, _as_num(ab.get("alpha"), 1.0) * 0.3)
        b = max(1.0, _as_num(ab.get("beta"), 1.0) * 0.3)
        state["supplier_reliability"][supplier] = {
            "alpha": a,
            "beta": b,
            "posterior_mean": a / (a + b) if (a + b) > 0 else 0.5,
            "n_samples": max(0, a + b - 2),
        }

    return state


# ---------------------------------------------------------------------------
# Game lifecycle
# ---------------------------------------------------------------------------

def _is_new_game(obs: dict, day: int) -> bool:
    """Detect whether the current call belongs to a different game than the
    one tracked in the in-process registry.

    We deliberately do NOT compare fingerprints across days: alerts, weather
    and cash change daily and would produce a different fingerprint every
    turn. Fingerprint is set once on day 1 and stored on the state object.
    """
    if _REGISTRY["state"] is None:
        return True
    prior_state = _REGISTRY["state"]
    prior_day = int(_as_num(prior_state.get("current_day"), 0))

    if day == 1 and prior_day >= 1:
        # We were already past day 1 in a prior game; this is a fresh one.
        return True
    if day < prior_day:
        # Day went backward — must be a different game.
        return True
    return False


def get_or_create_game(
    obs: dict,
    day: int,
    scenario: str | None = None,
    seed: int | None = None,
    team_name: str | None = None,
) -> tuple[str, Path, dict]:
    """Returns (game_id, game_dir, state). Handles new-game detection,
    state initialization, and priors seeding on day 1."""
    _ensure_dirs()

    if _is_new_game(obs, day):
        game_id = make_game_id(obs)
        game_dir = GAMES_DIR / game_id
        game_dir.mkdir(parents=True, exist_ok=True)
        state = init_state(obs, game_id)
        state = seed_state_from_priors(state, obs)
        write_meta(game_dir, obs, game_id,
                   scenario=scenario, seed=seed, team_name=team_name)
        write_state(game_dir, state)
        _REGISTRY["game_id"] = game_id
        _REGISTRY["game_dir"] = game_dir
        _REGISTRY["state"] = state
        print(f"[state] NEW GAME {game_id} fp={state['scenario_fingerprint'][:8]} "
              f"scenario={scenario or '?'} seed={seed if seed is not None else '?'}")
    else:
        state = _REGISTRY["state"]
        state["current_day"] = int(_as_num(obs.get("day"), default=day))

    return _REGISTRY["game_id"], _REGISTRY["game_dir"], _REGISTRY["state"]


def persist_day(
    game_dir: Path,
    state: dict,
    day: int,
    obs: dict,
    rule_actions: list,
    llm_actions: list,
    final_actions: list,
) -> None:
    """One-shot per-turn persistence: state.json + day_NN.json + decisions.jsonl."""
    write_state(game_dir, state)
    write_day_log(game_dir, day, obs, rule_actions, llm_actions, final_actions)
    for action in final_actions:
        if not isinstance(action, dict):
            continue
        append_decision(game_dir, {
            "day": day,
            "tool": action.get("tool"),
            "args": action.get("args"),
            "source": action.get("_source", "merged"),
        })


def finalize_game(score_data: dict | None) -> dict | None:
    """Write summary.json, merge into priors, reset in-process registry.
    Safe to call multiple times; no-ops if there's no active game."""
    if not _REGISTRY["game_dir"] or not _REGISTRY["state"]:
        return None
    game_dir = _REGISTRY["game_dir"]
    state = _REGISTRY["state"]

    score_block = (score_data or {}).get("score") or {}
    summary = {
        "game_id": state.get("game_id"),
        "scenario_fingerprint": state.get("scenario_fingerprint"),
        "final_score": score_block.get("total_score"),
        "score_decomposition": score_block,
        "days_survived": (score_data or {}).get("days_survived"),
        "final_cash": (score_data or {}).get("final_cash"),
        "stockout_days": state.get("stockout_days", []),
        "alerts_seen": state.get("alerts_seen", []),
        "scenario_flags": state.get("scenario_flags", {}),
        "supplier_reliability_final": state.get("supplier_reliability", {}),
        "dow_covers_observed": state.get("covers_by_dow", {}),
        "dish_sales_final": state.get("dish_sales", {}),
        "reputation_trajectory": state.get("reputation_trajectory", []),
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_write(
        game_dir / "summary.json",
        json.dumps(summary, indent=2, default=str),
    )

    try:
        update_priors_from_summary(summary)
    except Exception as e:
        print(f"[priors update] {e}")

    _REGISTRY["game_id"] = None
    _REGISTRY["game_dir"] = None
    _REGISTRY["state"] = None
    return summary


def current_state() -> dict | None:
    """Accessor for the in-process active state (used by legacy code paths)."""
    return _REGISTRY["state"]


def current_game_dir() -> Path | None:
    return _REGISTRY["game_dir"]
