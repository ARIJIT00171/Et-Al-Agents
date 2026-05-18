"""LLM-led agent with rule guardrails + persistent state + signal extraction.

v4: Adds Layer 1 (persistence via agent_state) and Layer 2 (signal extraction
via agent_signals). Existing rules + LLM logic preserved unchanged so we can
measure the impact of the new layers in isolation. Layers 3 and 4 land later.

Key v4 behaviors:
  - _state is now per-game, file-backed; no more module-level leak across
    seed/scenario eval loops.
  - 13 previously-ignored observation fields are extracted into state every
    turn (dishes_unavailable_at, kitchen_bottleneck_hours, etc.).
  - Each turn writes day_NN.json (full obs + actions) and appends to
    decisions.jsonl. At game end, summary.json is written and priors updated.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

os.environ.setdefault("RESTBENCH_URL", "http://52.48.183.209:8001")
os.environ.setdefault("AGENT_MODEL", "openai/gpt-5.1")
# OPENAI_API_KEY must be set externally (do not commit secrets).
# export OPENAI_API_KEY=sk-...   (or set in your shell / .env)

# === HTTPx retry monkey-patch ===
# Patches BOTH the LLM proxy calls and the game server calls in runner.py
import httpx
_original_post = httpx.Client.post
_original_get = httpx.Client.get


def _retry(method_name, original):
    def wrapped(self, *args, **kwargs):
        last = None
        for attempt in range(4):
            try:
                return original(self, *args, **kwargs)
            except (httpx.RemoteProtocolError, httpx.ConnectError,
                    httpx.ReadTimeout, httpx.ReadError) as e:
                last = e
                wait = min(2 ** attempt, 8)
                print(f"[httpx {method_name} retry {attempt+1}] {type(e).__name__}; sleep {wait}s")
                time.sleep(wait)
        raise last
    return wrapped


httpx.Client.post = _retry("post", _original_post)
httpx.Client.get = _retry("get", _original_get)

import litellm

from agents.runner import run_game
from agents.agent_state import (
    get_or_create_game,
    persist_day,
    finalize_game,
)
from agents.agent_signals import (
    update_signals,
    signal_digest,
    active_flags,
    flag_active,
    in_decline,
    reviews_warning,
    reputation_degraded,
)

MODEL = os.getenv("AGENT_MODEL", "openai/gpt-5.1")
API_BASE = "http://litellm-production.eba-pvykax23.eu-west-1.elasticbeanstalk.com/"


# ============================================================
# Per-process metadata for the active game (set before run_game)
# ============================================================
_CURRENT_META = {"scenario": None, "seed": None, "team": "agent"}


def set_game_meta(scenario=None, seed=None, team=None):
    if scenario is not None:
        _CURRENT_META["scenario"] = scenario
    if seed is not None:
        _CURRENT_META["seed"] = seed
    if team is not None:
        _CURRENT_META["team"] = team


# ============================================================
# Safe accessors
# ============================================================
def g(obs, *keys, default=None):
    cur = obs
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur if cur is not None else default


def as_list(x):
    if x is None: return []
    if isinstance(x, list): return x
    return [x]


def as_num(x, default=0.0):
    try: return float(x)
    except (TypeError, ValueError): return default


# ============================================================
# State (file-backed, rebound per game)
# ============================================================
# `_state` is rebound at the top of every strategy() call to the per-game
# state dict loaded by agent_state.get_or_create_game(). All existing
# functions read/write it like a regular module global. We initialise it
# with the same keys the legacy code expects so that out-of-band imports
# don't trip up.
_state: dict = {
    "covers_by_dow": {},
    "dish_sales": {},
    "llm_notes": "",
    "history_log": [],
    "stockout_days": [],
}


DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKEND = {"Friday", "Saturday", "Sunday"}

DEFAULT_COVERS_BY_DOW = {
    "Monday": 110, "Tuesday": 140, "Wednesday": 155,
    "Thursday": 175, "Friday": 200, "Saturday": 280, "Sunday": 220,
}


def update_history(obs):
    today_dow = g(obs, "day_of_week")
    if today_dow not in DOW_ORDER:
        return
    idx = DOW_ORDER.index(today_dow)
    yesterday_dow = DOW_ORDER[(idx - 1) % 7]

    covers = as_num(g(obs, "service_summary", "total_covers"))
    rev = as_num(g(obs, "yesterday_revenue"))

    if covers > 20:
        arr = _state.setdefault("covers_by_dow", {}).setdefault(yesterday_dow, [])
        arr.append(covers)
        _state["covers_by_dow"][yesterday_dow] = arr[-4:]
    # Full-day stockouts: agent_signals.record_stockout_if_any handles
    # state["stockout_days"]; we don't duplicate it here.

    sold = g(obs, "service_summary", "dishes_sold", default={}) or {}
    for dish, count in sold.items():
        c = as_num(count)
        if c > 0:
            arr = _state.setdefault("dish_sales", {}).setdefault(dish, [])
            arr.append(c)
            _state["dish_sales"][dish] = arr[-7:]

    if covers > 0 or rev > 0 or (rev == 0 and covers == 0 and as_num(g(obs, "day", default=0)) > 1):
        cash = as_num(g(obs, "cash"))
        flag = " [STOCKOUT]" if covers == 0 and rev == 0 else ""
        log = _state.setdefault("history_log", [])
        log.append(
            f"{yesterday_dow[:3]}: cov={covers:.0f} rev=€{rev:.0f} cash=€{cash:.0f}{flag}"
        )
        _state["history_log"] = log[-10:]


def expected_covers(dow, weather="sunny"):
    history = _state.get("covers_by_dow", {}).get(dow, [])
    base = sum(history) / len(history) if history else DEFAULT_COVERS_BY_DOW.get(dow, 150)
    if weather == "rainy": base *= 0.88
    elif weather == "sunny": base *= 1.04
    return base


# ============================================================
# Forecast-based reorder with weekend stockpile
# ============================================================
def project_needs(menu, dow_today, days_ahead, weather_forecast):
    from collections import defaultdict
    total = defaultdict(float)
    idx = DOW_ORDER.index(dow_today) if dow_today in DOW_ORDER else 0
    active = [m for m in menu if g(m, "is_active", default=True)]
    if not active:
        return {}
    n_active = len(active)

    for offset in range(days_ahead):
        dow = DOW_ORDER[(idx + offset) % 7]
        weather = weather_forecast[offset] if offset < len(weather_forecast) else "sunny"
        covers = expected_covers(dow, weather)
        per_dish = covers / n_active
        for m in active:
            for ing in as_list(g(m, "ingredients", default=[])):
                iname = g(ing, "ingredient")
                qty = as_num(g(ing, "quantity_kg"))
                if iname and qty > 0:
                    total[iname] += qty * per_dish
    return dict(total)


def pick_supplier_safe(ingredient, suppliers):
    candidates = [
        s for s in suppliers
        if isinstance(g(s, "ingredients", default={}) or {}, dict)
        and ingredient in (g(s, "ingredients", default={}) or {})
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda s: as_num((g(s, "ingredients", default={}) or {}).get(ingredient, 999)),
    )


def rule_reorder(obs, day):
    actions = []
    inventory = as_list(g(obs, "inventory", default=[]))
    suppliers = as_list(g(obs, "supplier_catalog", default=[]))
    menu = as_list(g(obs, "menu_book", default=[]))
    dow = g(obs, "day_of_week", default="Monday")
    weather_today = g(obs, "weather_today", default="sunny")
    weather_forecast = [weather_today] + as_list(g(obs, "weather_forecast", default=[]))
    days_remaining = int(as_num(g(obs, "days_remaining", default=30)))
    cash = as_num(g(obs, "cash"))

    if not inventory or not suppliers or not menu:
        return actions

    inv_map = {}
    for item in inventory:
        ing = g(item, "ingredient")
        if not ing: continue
        usable = sum(
            as_num(g(b, "quantity_kg"))
            for b in as_list(g(item, "batches", default=[]))
            if as_num(g(b, "expires_in_days"), default=99) >= 0
        )
        inv_map[ing] = usable

    pending_map = {}
    for o in as_list(g(obs, "pending_orders", default=[])):
        ing = g(o, "ingredient")
        if ing:
            pending_map[ing] = pending_map.get(ing, 0) + as_num(g(o, "quantity_kg"))

    ingredients = set()
    for m in menu:
        if not g(m, "is_active", default=True): continue
        for ing in as_list(g(m, "ingredients", default=[])):
            iname = g(ing, "ingredient")
            if iname: ingredients.add(iname)

    # Horizon: how many days ahead to plan for
    if dow == "Thursday":
        horizon_extra = 5
    elif dow == "Friday":
        horizon_extra = 4
    elif dow == "Saturday":
        horizon_extra = 3
    elif cash > 8000:
        horizon_extra = 4
    elif cash > 4000:
        horizon_extra = 3
    else:
        horizon_extra = 2

    safety = 1.20

    # NEW (Layer 2 wired in): per-ingredient safety bumps from yesterday's
    # partial stockouts. agent_signals.update_ingredient_safety_bumps is
    # responsible for populating and decaying this dict each turn.
    safety_bumps = _state.get("ingredient_safety_bump", {}) or {}

    for ingredient in ingredients:
        best = pick_supplier_safe(ingredient, suppliers)
        if not best: continue
        lead = int(as_num(g(best, "lead_time_days"), default=2))
        total_days = min(lead + horizon_extra, days_remaining + 1)
        if total_days < 1: continue

        needs = project_needs(menu, dow, total_days, weather_forecast)
        effective_safety = safety + as_num(safety_bumps.get(ingredient), 0.0)
        needed_total = needs.get(ingredient, 0) * effective_safety

        on_hand = inv_map.get(ingredient, 0)
        already_pending = pending_map.get(ingredient, 0)
        gap = needed_total - on_hand - already_pending
        if gap <= 0: continue

        min_order = as_num(g(best, "min_order_kg"), default=5)
        order_qty = max(min_order, gap)
        per_day = needs.get(ingredient, 0) / total_days if total_days > 0 else 0
        max_useful = per_day * (days_remaining + lead + 1)
        if max_useful > 0:
            order_qty = min(order_qty, max_useful * 1.2)
        order_qty = round(order_qty, 1)

        if order_qty < min_order: continue
        supplier_name = g(best, "name")
        if not supplier_name: continue

        actions.append({
            "tool": "place_order",
            "args": {"supplier": supplier_name, "ingredient": ingredient, "quantity_kg": order_qty},
            "_source": "rule_reorder",
        })
    return actions


def rule_bankruptcy_guard(obs, day):
    cash = as_num(g(obs, "cash"), default=0)
    yesterday_costs = as_num(g(obs, "yesterday_total_costs"), default=1500)
    runway = cash / max(yesterday_costs, 1)

    if cash < 1500 or runway < 1.5:
        return [
            {"tool": "set_marketing_spend", "args": {"amount": 0}, "_source": "bankruptcy_guard"},
            {"tool": "set_staff_level", "args": {"level": 4}, "_source": "bankruptcy_guard"},
        ]
    return []


# ============================================================
# Encoder
# ============================================================
def encode(obs):
    lines = []
    try:
        day = g(obs, "day", default="?")
        dow = g(obs, "day_of_week", default="?")
        remaining = g(obs, "days_remaining", default="?")
        cash = as_num(g(obs, "cash"))
        rev = as_num(g(obs, "yesterday_revenue"))
        cost = as_num(g(obs, "yesterday_total_costs"))

        lines.append(f"DAY {day} ({dow}), {remaining} days remaining")
        lines.append(f"Cash €{cash:.0f} | Yesterday rev €{rev:.0f}, costs €{cost:.0f} (profit €{rev-cost:.0f})")
        lines.append(f"Weather: {g(obs, 'weather_today', default='?')} | forecast: {','.join(as_list(g(obs, 'weather_forecast', default=[])))}")
        lines.append(f"Reputation: {g(obs, 'reputation_band', default='?')} | Trend: {g(obs, 'customer_trend', default='?')}")
        lines.append("")

        # NEW (Layer 2): signal digest. Compact summary of all extracted signals.
        digest = signal_digest(_state)
        if digest:
            lines.append("=== SIGNAL DIGEST ===")
            lines.append(digest)
            lines.append("")

        lines.append("LEARNED DEMAND (avg covers per DOW this game):")
        for d in DOW_ORDER:
            hist = _state.get("covers_by_dow", {}).get(d, [])
            if hist:
                lines.append(f"  {d}: avg={sum(hist)/len(hist):.0f} (n={len(hist)})")
        lines.append("")

        if _state.get("history_log"):
            lines.append("RECENT DAYS: " + " | ".join(_state["history_log"][-7:]))
            lines.append("")

        if _state.get("stockout_days"):
            lines.append(f"PRIOR STOCKOUTS on: {', '.join(_state['stockout_days'])}")
            lines.append("")

        inv = as_list(g(obs, "inventory", default=[]))
        if inv:
            lines.append("INVENTORY:")
            for item in inv:
                name = g(item, "ingredient", default="?")
                total = as_num(g(item, "total_kg"))
                batches = as_list(g(item, "batches", default=[]))
                batch_str = ",".join(
                    f"{as_num(g(b, 'quantity_kg')):.1f}@{as_num(g(b, 'expires_in_days')):.0f}d"
                    for b in batches
                )
                today = sum(
                    as_num(g(b, "quantity_kg")) for b in batches
                    if as_num(g(b, "expires_in_days"), default=99) <= 0
                )
                flag = f" [USE TODAY {today:.1f}kg]" if today > 0 else ""
                lines.append(f"  {name}: {total:.1f}kg [{batch_str}]{flag}")
            lines.append("")

        menu = as_list(g(obs, "menu_book", default=[]))
        active = set(as_list(g(obs, "active_menu", default=[])))
        if menu:
            lines.append("MENU (name | base€ | current€ | active | avg_sold):")
            for m in menu:
                name = g(m, "name", default="?")
                base = as_num(g(m, "base_price"))
                cur = as_num(g(m, "current_price"))
                is_active = "Y" if (not active or name in active) and g(m, "is_active", default=True) else "N"
                sales_hist = _state.get("dish_sales", {}).get(name, [])
                avg = f"{sum(sales_hist)/len(sales_hist):.0f}" if sales_hist else "n/a"
                max_p = round(base * 1.19, 2)
                min_p = round(base * 0.81, 2)
                lines.append(f"  {name} | base={base:.1f} | now={cur:.1f} | active={is_active} | avg_sold={avg} | price_range=€{min_p}-{max_p}")
            lines.append("")

        s = g(obs, "service_summary", default={}) or {}
        if s:
            lines.append(
                f"YESTERDAY: {as_num(s.get('total_covers')):.0f} covers, "
                f"walkouts={s.get('walkout_band', 'None')}, "
                f"peak_util={as_num(s.get('table_utilization_peak')):.0%}"
            )

        lines.append(f"Current staff: {g(obs, 'staff_level', default='?')}")

        if _state.get("llm_notes"):
            lines.append("")
            lines.append("YOUR NOTES FROM YESTERDAY:")
            lines.append(_state["llm_notes"][:1500])

    except Exception as e:
        return f"[encode error: {e}]\n" + json.dumps(obs, separators=(",", ":"))

    return "\n".join(lines)


# ============================================================
# LLM
# ============================================================
SYSTEM_PROMPT = """\
You manage an Italian restaurant for 30 days. GOAL: maximize NET PROFIT.
Target: €40k+ profit. Rules already handle ingredient ordering; do NOT call place_order.

PROFIT MATH:
- Daily fixed costs ~€300 + staff (€120 each) + marketing
- Each cover yields ~€17 revenue, ~€5 ingredient cost = €12 contribution
- Break-even: ~120 covers/day at staff=10. More staff needs more covers.
- Weekend (Fri-Sun) covers can be 200-300+. Weekday 80-180.

YOUR DAILY DECISIONS (output JSON array of tool calls):
1. set_staff_level (3-15): match demand. Slow Mon/Tue: 6-8. Wed/Thu: 8-10. Fri: 11. Sat/Sun: 12-13.
2. set_marketing_spend (0-250): low-cash → 0. Slow Mon/Tue → 0-50. Weekend sunny → 200-250.
3. set_price (0.85x-1.19x base):
   - Dishes selling 25+/day: raise to 1.15-1.19x
   - Dishes selling 15-25/day: raise to 1.08-1.15x
   - Dishes selling 10-15/day: keep near 1.0x
   - Dishes selling <10/day: drop to 0.90-0.95x or drop from menu
4. set_menu (≥5 dishes): drop slow-selling or high-waste dishes (especially Grilled Salmon — short shelf life)
5. run_happy_hour: ONLY on slow Tue/Wed with cash > 6k
6. offer_daily_special: pick the dish using the MOST expiring stock today
7. save_notes (max 500 chars): record what's working — pricing tiers, observations

CRITICAL RULES:
- Use EXACT dish/ingredient names from the observation (case-sensitive!)
- NEVER call place_order — rules handle this
- Be AGGRESSIVE on pricing; conservative prices = lost profit
- If yesterday had walkouts, RAISE prices (demand exceeds capacity)
- If cash trending down, cut staff and marketing immediately

OUTPUT: A JSON array. No markdown, no commentary, no code fences.
Example:
[
  {"tool": "set_staff_level", "args": {"level": 8}},
  {"tool": "set_marketing_spend", "args": {"amount": 100}},
  {"tool": "set_price", "args": {"dish": "Pizza Margherita", "price": 16.5}},
  {"tool": "offer_daily_special", "args": {"dish": "Mushroom Risotto"}},
  {"tool": "save_notes", "args": {"text": "..."}}
]
"""


def extract_json_array(text):
    """Robust JSON array extraction with multiple fallbacks."""
    if not text:
        return None
    try:
        v = json.loads(text)
        if isinstance(v, list):
            return v
    except json.JSONDecodeError:
        pass

    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        v = json.loads(cleaned)
        if isinstance(v, list):
            return v
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[\s*(?:\{.*?\}\s*,?\s*)+\]", cleaned, re.DOTALL)
    if match:
        try:
            v = json.loads(match.group(0))
            if isinstance(v, list):
                return v
        except json.JSONDecodeError:
            pass

    fixed = re.sub(r",\s*([}\]])", r"\1", cleaned)
    fixed = re.sub(r"}\s*{", "},{", fixed)
    try:
        v = json.loads(fixed)
        if isinstance(v, list):
            return v
    except json.JSONDecodeError:
        pass

    return None


def run_llm(obs, day):
    try:
        obs_str = encode(obs)
        user_msg = (
            f"Day {day}/30. Output JSON array of actions to maximize TOTAL profit over remaining days.\n\n"
            f"{obs_str}\n\n"
            f"Include save_notes with key strategic observations. Be aggressive on pricing."
        )

        response = litellm.completion(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=1500,
            api_key=os.environ["OPENAI_API_KEY"],
            api_base=API_BASE,
        )
        content = response.choices[0].message.content or ""
        parsed = extract_json_array(content)
        if not parsed:
            print(f"[day {day}] LLM returned unparseable content: {content[:200]}")
            return []

        for a in parsed:
            if isinstance(a, dict) and a.get("tool") == "save_notes":
                txt = a.get("args", {}).get("text", "")
                if txt:
                    _state["llm_notes"] = str(txt)[:1500]
            if isinstance(a, dict):
                a.setdefault("_source", "llm")
        return parsed
    except Exception as e:
        print(f"[day {day}] LLM error: {type(e).__name__}: {e}")
        return []


# ============================================================
# Sanitize + merge
# ============================================================
VALID_TOOLS = {
    "place_order": {"supplier", "ingredient", "quantity_kg"},
    "set_staff_level": {"level"},
    "set_price": {"dish", "price"},
    "set_menu": {"dishes"},
    "set_marketing_spend": {"amount"},
    "run_happy_hour": set(),
    "offer_daily_special": {"dish"},
    "save_notes": {"text"},
}


def _match_case_insensitive(target, valid_set):
    if not target:
        return None
    target_l = str(target).strip().lower()
    for v in valid_set:
        if v and str(v).lower() == target_l:
            return v
    return None


def sanitize_actions(actions, obs):
    suppliers = as_list(g(obs, "supplier_catalog", default=[]))
    carries = {
        g(s, "name"): set((g(s, "ingredients", default={}) or {}).keys())
        for s in suppliers if g(s, "name")
    }
    menu = as_list(g(obs, "menu_book", default=[]))
    valid_dishes = {g(m, "name") for m in menu if g(m, "name")}
    base_price = {g(m, "name"): as_num(g(m, "base_price")) for m in menu if g(m, "name")}
    valid_suppliers = set(carries.keys())

    cash = as_num(g(obs, "cash"))
    is_low_cash = cash < 4000
    is_crisis = cash < 1500

    out = []
    drops = []
    for a in actions:
        if not isinstance(a, dict):
            drops.append("not-dict")
            continue
        tool = a.get("tool")
        if tool not in VALID_TOOLS:
            drops.append(f"unknown-tool:{tool}")
            continue
        args = dict(a.get("args", {}) or {})
        source = a.get("_source", "unknown")

        if tool == "place_order":
            sup_in = args.get("supplier")
            ing_in = args.get("ingredient")
            sup = _match_case_insensitive(sup_in, valid_suppliers) or sup_in
            if sup not in valid_suppliers:
                drops.append(f"bad-supplier:{sup_in}")
                continue
            ing = _match_case_insensitive(ing_in, carries.get(sup, set())) or ing_in
            if ing not in carries.get(sup, set()):
                drops.append(f"bad-ingredient:{sup}/{ing_in}")
                continue
            qty = as_num(args.get("quantity_kg"))
            if qty <= 0:
                drops.append("bad-qty")
                continue
            args = {"supplier": sup, "ingredient": ing, "quantity_kg": round(qty, 1)}

        elif tool == "set_staff_level":
            level = int(as_num(args.get("level"), default=8))
            if is_crisis: level = min(level, 5)
            elif is_low_cash: level = min(level, 8)
            level = max(3, min(15, level))
            args = {"level": level}

        elif tool == "set_marketing_spend":
            amt = int(as_num(args.get("amount"), default=100))
            if is_crisis: amt = 0
            elif is_low_cash: amt = min(amt, 50)
            amt = max(0, min(250, amt))
            args = {"amount": amt}

        elif tool == "set_price":
            d_in = args.get("dish")
            dish = _match_case_insensitive(d_in, valid_dishes) or d_in
            if dish not in valid_dishes:
                drops.append(f"bad-dish-price:{d_in}")
                continue
            price = as_num(args.get("price"))
            base = base_price.get(dish, price)
            if base > 0:
                price = max(base * 0.81, min(base * 1.19, price))
            args = {"dish": dish, "price": round(price, 2)}

        elif tool == "offer_daily_special":
            d_in = args.get("dish")
            dish = _match_case_insensitive(d_in, valid_dishes) or d_in
            if dish not in valid_dishes:
                drops.append(f"bad-dish-spec:{d_in}")
                continue
            args = {"dish": dish}

        elif tool == "set_menu":
            dishes_in = args.get("dishes", [])
            if not isinstance(dishes_in, list):
                drops.append("set_menu-not-list")
                continue
            dishes = []
            for d in dishes_in:
                m = _match_case_insensitive(d, valid_dishes)
                if m: dishes.append(m)
            if len(dishes) < 5:
                drops.append(f"set_menu-too-few:{len(dishes)}")
                continue
            args = {"dishes": dishes}

        elif tool == "save_notes":
            txt = str(args.get("text", ""))[:4000]
            args = {"text": txt}

        out.append({"tool": tool, "args": args, "_source": source})

    if drops:
        print(f"  [sanitize dropped]: {drops}")
    return out


def merge_actions(rule_actions, llm_actions):
    rule_actions = rule_actions or []
    llm_actions = llm_actions or []
    by_key = {}

    def key_of(a):
        tool = a.get("tool")
        args = a.get("args", {}) or {}
        if tool in ("set_staff_level", "set_marketing_spend", "run_happy_hour", "set_menu", "save_notes"):
            return (tool,)
        return (tool, args.get("ingredient") or args.get("dish") or args.get("supplier"))

    bankruptcy_setters = set()
    for a in rule_actions:
        if not isinstance(a, dict) or not a.get("tool"):
            continue
        k = key_of(a)
        if a.get("tool") in ("set_staff_level", "set_marketing_spend"):
            bankruptcy_setters.add(k)
        by_key[k] = a

    for a in llm_actions:
        if not isinstance(a, dict) or not a.get("tool"):
            continue
        if a.get("tool") == "place_order":
            continue
        k = key_of(a)
        if k in bankruptcy_setters:
            continue
        by_key[k] = a

    return list(by_key.values())


def safe_default_actions():
    return [
        {"tool": "set_staff_level", "args": {"level": 7}, "_source": "fallback"},
        {"tool": "set_marketing_spend", "args": {"amount": 50}, "_source": "fallback"},
    ]


# ============================================================
# Strategy entry point
# ============================================================
def strategy(observation_raw, day):
    global _state

    # --- Parse observation ---
    try:
        obs = json.loads(observation_raw) if isinstance(observation_raw, str) else observation_raw
    except Exception:
        return safe_default_actions()
    if not isinstance(obs, dict):
        return safe_default_actions()

    # --- Layer 1: load/create per-game state ---
    try:
        game_id, game_dir, state_loaded = get_or_create_game(
            obs, day,
            scenario=_CURRENT_META.get("scenario"),
            seed=_CURRENT_META.get("seed"),
            team_name=_CURRENT_META.get("team"),
        )
        # Rebind module-level _state to the persistent dict. Existing
        # functions continue to read/write it as if nothing changed.
        _state = state_loaded
    except Exception as e:
        print(f"[state init] {e}")
        # Fall back to existing module-level _state if persistence fails

    # --- Layer 2: extract signals from observation into state ---
    try:
        update_signals(_state, obs)
    except Exception as e:
        print(f"[signals] {e}")

    # --- Existing per-game history (legacy bookkeeping) ---
    try:
        update_history(obs)
    except Exception as e:
        print(f"[update_history] {e}")

    # --- Existing rules ---
    rule_actions = []
    try:
        rule_actions.extend(rule_reorder(obs, day))
    except Exception as e:
        print(f"[rule_reorder] {e}")
    try:
        rule_actions.extend(rule_bankruptcy_guard(obs, day))
    except Exception as e:
        print(f"[rule_bankruptcy_guard] {e}")

    # --- Existing LLM ---
    try:
        llm_actions = run_llm(obs, day)
    except Exception as e:
        print(f"[day {day}] LLM wrapper failed: {e}")
        llm_actions = []

    # --- Merge + sanitize ---
    merged = merge_actions(rule_actions, llm_actions)
    final = sanitize_actions(merged, obs)

    # --- Layer 1: persist this day ---
    try:
        if game_dir is not None:
            persist_day(game_dir, _state, day, obs, rule_actions, llm_actions, final)
    except Exception as e:
        print(f"[persist day {day}] {e}")

    # --- Status line ---
    cash = as_num(g(obs, "cash"))
    dow = g(obs, "day_of_week", default="?")
    tools_in_final = sorted({a["tool"] for a in final})
    flags = active_flags(_state)
    flag_str = f" flags={','.join(flags)}" if flags else ""
    try:
        print(
            f"[day {day} {dow}] cash EUR{cash:.0f} | "
            f"{len(rule_actions)}r+{len(llm_actions)}l->{len(final)} "
            f"{tools_in_final}{flag_str}"
        )
    except UnicodeEncodeError:
        # Windows cp1252 fallback
        print(f"[day {day} {dow}] cash {cash:.0f} | "
              f"{len(rule_actions)}r+{len(llm_actions)}l->{len(final)} "
              f"{tools_in_final}{flag_str}".encode('ascii', 'replace').decode('ascii'))

    # Strip internal _source field before sending to runner
    return [{"tool": a["tool"], "args": a["args"]} for a in final]


# ============================================================
# Run-game wrapper that finalises persistence at game end
# ============================================================
def run_one_game(scenario, seed, team_name="C34"):
    set_game_meta(scenario=scenario, seed=seed, team=team_name)
    result = None
    try:
        result = run_game(strategy, team_name=team_name,
                          seed=seed, scenario=scenario)
        return result
    finally:
        try:
            summary = finalize_game(result)
            if summary and summary.get("final_score") is not None:
                print(f"[finalize] saved summary | final_score={summary.get('final_score')}")
        except Exception as e:
            print(f"[finalize] {e}")


if __name__ == "__main__":
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY first.")
        sys.exit(1)
    print(f"Using model: {MODEL}")
    seeds = [7, 55, 99]
    scenario_list = ["baseline","renovation", "supply_crisis", "tourist_season"]

    for seed in seeds:
        for scenario in scenario_list:
            result = run_one_game(scenario=scenario, seed=seed, team_name="Et_al_Agents")
            print(result)
