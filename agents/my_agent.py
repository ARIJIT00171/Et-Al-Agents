"""LLM agent template — copy this and improve the prompt to build your agent.

Uses LiteLLM so you can swap models easily via the AGENT_MODEL env var.
This template sends the raw observation to the LLM with a minimal prompt.
It works, but there's a LOT of room to improve:
  - Write a better system prompt with domain strategy
  - Add conversation history so the LLM remembers previous days
  - Filter/summarize the observation to focus on what matters
  - Tune temperature, model choice, etc.
"""

from __future__ import annotations

import json
import os
import sys

import openai

from agents.runner import run_game

MODEL = os.getenv("AGENT_MODEL", "gpt-4o-mini")

client = openai.OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY", ""),
    base_url=os.environ.get(
        "OPENAI_API_BASE",
        "http://litellm-production.eba-pvykax23.eu-west-1.elasticbeanstalk.com",
    ),
)

SYSTEM_PROMPT = """\
You manage an Italian restaurant for 30 simulated days. Each day you receive
an observation (JSON) describing your restaurant's state: cash, inventory,
suppliers, menu, reputation, yesterday's service results, and more.

Respond with ONLY a JSON array of tool calls. No explanation, no markdown.

Available tools:
- place_order: {"tool": "place_order", "args": {"supplier": "...", "ingredient": "...", "quantity_kg": N}}
- set_staff_level: {"tool": "set_staff_level", "args": {"level": N}}  (range: 3-15)
- set_price: {"tool": "set_price", "args": {"dish": "...", "price": N}}  (0.8x-1.2x base)
- set_menu: {"tool": "set_menu", "args": {"dishes": [...]}}  (min 5 dishes)
- set_marketing_spend: {"tool": "set_marketing_spend", "args": {"amount": N}}  (0-500 EUR)
- run_happy_hour: {"tool": "run_happy_hour", "args": {}}
- offer_daily_special: {"tool": "offer_daily_special", "args": {"dish": "..."}}
- save_notes: {"tool": "save_notes", "args": {"text": "..."}}  (up to 4000 chars, persists)

Your score = net_profit - penalties (satisfaction, reputation, walkouts, waste).
Going bankrupt (cash < 0) = -100,000 score. Survival is priority #1.

Use the exact supplier, ingredient, and dish names from the observation."""


def strategy(observation: dict, day: int) -> list[dict]:
    user_msg = f"Day {day}/30. Here is today's observation:\n\n{json.dumps(observation, indent=2)}"

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        print(response)
        content = response.choices[0].message.content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

        tool_calls = json.loads(content)
        if not isinstance(tool_calls, list):
            return []
        return tool_calls

    except Exception as e:
        print(f"  LLM error on day {day}: {e}")
        return []


def _summarize_observation(obs: dict) -> dict:
    """Trim the observation to the fields the agent needs to act.

    The LiteLLM proxy rejects request bodies above ~8KB with HTTP 403, so the
    raw observation (~7.5KB) plus system prompt overflows the limit. This
    filter drops verbose history/batch detail while keeping the high-signal
    fields the README calls out (dishes_unavailable_at, pending_orders,
    supplier catalog basics, inventory totals + earliest expiry, alerts).
    """
    slim: dict = {
        "day": obs.get("day"),
        "day_of_week": obs.get("day_of_week"),
        "days_remaining": obs.get("days_remaining"),
        "cash": obs.get("cash"),
        "staff_level": obs.get("staff_level"),
        "reputation_band": obs.get("reputation_band"),
        "customer_trend": obs.get("customer_trend"),
        "weather_today": obs.get("weather_today"),
        "weather_forecast": obs.get("weather_forecast"),
        "alerts": obs.get("alerts"),
        "pending_orders": obs.get("pending_orders"),
        "active_menu": obs.get("active_menu"),
        "notes": obs.get("notes"),
    }

    inv = obs.get("inventory") or {}
    slim_inv: dict = {}
    if isinstance(inv, dict):
        for name, item in inv.items():
            if not isinstance(item, dict):
                continue
            batches = item.get("batches") or []
            earliest = None
            for b in batches:
                d = b.get("expires_day") if isinstance(b, dict) else None
                if d is not None and (earliest is None or d < earliest):
                    earliest = d
            slim_inv[name] = {
                "kg": item.get("total_kg") if "total_kg" in item else item.get("kg"),
                "earliest_expiry_day": earliest,
            }
    slim["inventory"] = slim_inv

    ss = obs.get("service_summary")
    if isinstance(ss, dict):
        slim["service_summary"] = {
            "dishes_unavailable_at": ss.get("dishes_unavailable_at"),
            "total_covers": ss.get("total_covers"),
            "total_revenue": ss.get("total_revenue"),
            "walkouts": ss.get("walkouts"),
            "stockouts": ss.get("stockouts"),
        }

    cat = obs.get("supplier_catalog") or {}
    slim_cat: dict = {}
    if isinstance(cat, dict):
        for sup, info in cat.items():
            if not isinstance(info, dict):
                continue
            slim_cat[sup] = {
                "ingredients": info.get("ingredients"),
                "prices": info.get("prices"),
                "lead_days": info.get("lead_days"),
                "delivery_days": info.get("delivery_days"),
                "min_order_kg": info.get("min_order_kg"),
            }
    slim["supplier_catalog"] = slim_cat

    mb = obs.get("menu_book") or {}
    slim_mb: dict = {}
    if isinstance(mb, dict):
        for dish, info in mb.items():
            if not isinstance(info, dict):
                continue
            slim_mb[dish] = {
                "base_price": info.get("base_price"),
                "current_price": info.get("current_price"),
                "active": info.get("active"),
            }
    slim["menu_book"] = slim_mb

    return slim


def strategy_slim(observation: dict, day: int) -> list[dict]:
    slim = _summarize_observation(observation)
    user_msg = f"Day {day}/30. Observation (summary):\n\n{json.dumps(slim, indent=2)}"

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        content = response.choices[0].message.content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

        tool_calls = json.loads(content)
        if not isinstance(tool_calls, list):
            return []
        return tool_calls

    except Exception as e:
        print(f"  LLM error on day {day}: {e}")
        return []


SYSTEM_PROMPT_SMART = """\
You run an Italian restaurant for 30 days. Reply with ONLY a JSON array of tool calls. No prose, no markdown.

Every tool call MUST have this exact shape:
  {"tool": "<tool_name>", "args": { ... }}

Example reply:
[
  {"tool": "place_order", "args": {"supplier": "Fresh Farms NL", "ingredient": "Chicken", "quantity_kg": 10}},
  {"tool": "set_staff_level", "args": {"level": 8}}
]

Tools and their args:
- place_order: {"supplier": str, "ingredient": str, "quantity_kg": number >= supplier.min_order_kg}
- set_staff_level: {"level": int 3..15}
- set_price: {"dish": str, "price": number in [price_min, price_max] for that dish}
- set_menu: {"dishes": [>=5 dish names]}
- set_marketing_spend: {"amount": number 0..500}
- run_happy_hour: {}
- offer_daily_special: {"dish": active dish name}
- save_notes: {"text": str up to 4000 chars}  (persists; record orders + expected arrival day)

Rules (violations silently rejected):
1. Use EXACT names from the observation.
2. set_price: stay within [price_min, price_max] per dish. Never outside. set_price strictly > price_min (use price_min + 0.05 minimum).
3. Each supplier delivers only on its delivery_days, with lead_time_days delay. Order arrives on the next delivery_day >= today + lead_time_days. Plan ahead.
4. Daily demand ~100-160 covers, split across active dishes (~25 covers/dish/day baseline).
5. Stockouts kill you. If any active dish has portions_possible < 80, order its bottleneck_ingredient NOW (respect min_order_kg). A safety-net layer auto-orders 10kg for any dish < 80 portions, so you don't need to be perfect — focus on big orders for high-demand dishes.
6. Don't over-order perishables (shelf_life_days given). Order ~3-5 days of demand at a time.
7. CASH DISCIPLINE: starting cash 15000, daily overhead is ~300 fixed + 120/staff. To survive 30 days you must keep cash > 2000 buffer.
   - Set staff_level to 5 on day 1 (saves ~360/day vs default 8). Raise to 6-7 only if you see walkouts or wait_times high.
   - set_marketing_spend at 0 unless reputation is "Poor" or "Fair". It rarely pays back.
   - Skip run_happy_hour unless cash > 8000 AND reputation is Good+.
8. Bankrupt (cash < 0) = -100,000. Survive first, optimize second."""


def _summarize_observation_v2(obs: dict) -> dict:
    """Detailed, action-oriented summary. Handles the real list-of-dicts structure
    and precomputes the signals the LLM keeps getting wrong:
      - price_min / price_max per dish (so set_price never goes out of band)
      - portions_possible per active dish (the clearest stockout signal)
    """
    inv_list = obs.get("inventory") or []
    inv_map: dict = {}
    for it in inv_list:
        if not isinstance(it, dict):
            continue
        name = it.get("ingredient")
        if not name:
            continue
        batches = it.get("batches") or []
        soonest = None
        for b in batches:
            d = b.get("expires_in_days") if isinstance(b, dict) else None
            if d is not None and (soonest is None or d < soonest):
                soonest = d
        inv_map[name] = {
            "kg": it.get("total_kg", 0),
            "shelf_life_days": it.get("shelf_life_days"),
            "earliest_expiry_in_days": soonest,
        }

    sup_list = obs.get("supplier_catalog") or []
    suppliers: dict = {}
    for s in sup_list:
        if not isinstance(s, dict):
            continue
        nm = s.get("name")
        if not nm:
            continue
        suppliers[nm] = {
            "lead_time_days": s.get("lead_time_days"),
            "delivery_days": s.get("delivery_days"),
            "min_order_kg": s.get("min_order_kg"),
            "prices_eur_per_kg": s.get("ingredients"),
        }

    mb_list = obs.get("menu_book") or []
    menu_active: dict = {}
    menu_inactive: list = []
    for m in mb_list:
        if not isinstance(m, dict):
            continue
        nm = m.get("name")
        if not nm:
            continue
        base = m.get("base_price")
        ings = m.get("ingredients") or []
        bottleneck = None
        portions = None
        for ing in ings:
            if not isinstance(ing, dict):
                continue
            iname = ing.get("ingredient")
            qty = ing.get("quantity_kg")
            if iname is None or qty in (None, 0):
                continue
            on_hand = inv_map.get(iname, {}).get("kg", 0) or 0
            possible = int(on_hand // qty) if qty else 0
            if portions is None or possible < portions:
                portions = possible
                bottleneck = iname
        if m.get("is_active"):
            menu_active[nm] = {
                "base": base,
                "current_price": m.get("current_price"),
                "price_min": round(base * 0.8, 2) if isinstance(base, (int, float)) else None,
                "price_max": round(base * 1.2, 2) if isinstance(base, (int, float)) else None,
                "portions_possible": portions if portions is not None else 0,
                "bottleneck_ingredient": bottleneck,
            }
        else:
            menu_inactive.append(nm)

    ss = obs.get("service_summary")
    ss_slim = None
    if isinstance(ss, dict):
        ss_slim = {
            "dishes_unavailable_at": ss.get("dishes_unavailable_at"),
            "total_covers": ss.get("total_covers"),
            "total_revenue": ss.get("total_revenue"),
            "walkouts": ss.get("walkouts"),
            "stockouts": ss.get("stockouts"),
        }

    relevant_ings: set[str] = set()
    for m in mb_list:
        if isinstance(m, dict) and m.get("is_active"):
            for ing in (m.get("ingredients") or []):
                if isinstance(ing, dict) and ing.get("ingredient"):
                    relevant_ings.add(ing["ingredient"])

    inv_map = {k: v for k, v in inv_map.items() if k in relevant_ings}

    for sname, sinfo in list(suppliers.items()):
        prices = sinfo.get("prices_eur_per_kg") or {}
        trimmed = {ing: p for ing, p in prices.items() if ing in relevant_ings}
        if not trimmed:
            del suppliers[sname]
        else:
            sinfo["prices_eur_per_kg"] = trimmed

    pending = obs.get("pending_orders") or []
    if isinstance(pending, list):
        pending = pending[-8:]

    notes = obs.get("notes")
    if isinstance(notes, str) and len(notes) > 300:
        notes = notes[-300:]

    alerts = obs.get("alerts") or []
    if isinstance(alerts, list):
        alerts = alerts[-5:]

    return {
        "day": obs.get("day"),
        "day_of_week": obs.get("day_of_week"),
        "days_remaining": obs.get("days_remaining"),
        "cash": obs.get("cash"),
        "staff_level": obs.get("staff_level"),
        "reputation_band": obs.get("reputation_band"),
        "customer_trend": obs.get("customer_trend"),
        "weather_today": obs.get("weather_today"),
        "weather_forecast": obs.get("weather_forecast"),
        "alerts": alerts,
        "pending_orders": pending,
        "notes": notes,
        "service_summary_yesterday": ss_slim,
        "inventory_on_hand": inv_map,
        "suppliers": suppliers,
        "active_menu": menu_active,
        "inactive_dishes_available": menu_inactive,
    }


def _safety_net_orders(summary: dict, existing_calls: list[dict]) -> list[dict]:
    """For each active dish where portions_possible < 80, auto-add a place_order for
    its bottleneck ingredient (cheapest supplier, 10kg), unless the LLM already did
    or a pending_order covers it. Pure rule-based — guarantees we don't starve.
    """
    menu = summary.get("active_menu") or {}
    suppliers = summary.get("suppliers") or {}
    pending = summary.get("pending_orders") or []

    already_ordering: set[str] = set()
    for c in existing_calls:
        if c.get("tool") == "place_order":
            ing = c.get("args", {}).get("ingredient")
            if ing:
                already_ordering.add(ing)
    for p in pending:
        if isinstance(p, dict):
            ing = p.get("ingredient")
            if ing:
                already_ordering.add(ing)

    extras: list[dict] = []
    for dish, info in menu.items():
        if (info.get("portions_possible") or 0) >= 80:
            continue
        bn = info.get("bottleneck_ingredient")
        if not bn or bn in already_ordering:
            continue
        best_sup = None
        best_price = None
        for sname, sinfo in suppliers.items():
            prices = sinfo.get("prices_eur_per_kg") or {}
            if bn in prices:
                price = prices[bn]
                if best_price is None or price < best_price:
                    best_price = price
                    best_sup = sname
        if not best_sup:
            continue
        min_kg = suppliers[best_sup].get("min_order_kg") or 5
        qty = max(10.0, float(min_kg))
        extras.append({"tool": "place_order", "args": {
            "supplier": best_sup, "ingredient": bn, "quantity_kg": qty
        }})
        already_ordering.add(bn)

    return extras


_TOOL_SCHEMAS = {
    "place_order": {"supplier": str, "ingredient": str, "quantity_kg": (int, float)},
    "set_staff_level": {"level": int},
    "set_price": {"dish": str, "price": (int, float)},
    "set_menu": {"dishes": list},
    "set_marketing_spend": {"amount": (int, float)},
    "run_happy_hour": {},
    "offer_daily_special": {"dish": str},
    "save_notes": {"text": str},
}


def _sanitize_tool_calls(calls: list, summary: dict, day: int) -> list[dict]:
    """Drop / fix tool calls so the server never returns a 422.

    - Unknown tools dropped
    - Missing/wrong-typed args dropped
    - set_price clamped into [price_min, price_max]
    - set_staff_level clamped 3..15
    - set_marketing_spend clamped 0..500
    - place_order quantity raised to min_order_kg when below
    - set_menu padded to >=5 dishes (no-op if it can't be)
    """
    cleaned: list[dict] = []
    menu = summary.get("active_menu") or {}
    suppliers = summary.get("suppliers") or {}
    all_dishes = list(menu.keys()) + list(summary.get("inactive_dishes_available") or [])

    for c in calls:
        if not isinstance(c, dict):
            continue
        tool = c.get("tool")
        args = c.get("args") if isinstance(c.get("args"), dict) else None
        if tool is None and len(c) == 1:
            k, v = next(iter(c.items()))
            if k in _TOOL_SCHEMAS:
                tool = k
                args = v if isinstance(v, dict) else {}
        if tool not in _TOOL_SCHEMAS:
            continue
        if args is None:
            args = {}

        schema = _TOOL_SCHEMAS[tool]
        ok = True
        for field, typ in schema.items():
            v = args.get(field)
            if v is None or not isinstance(v, typ):
                ok = False
                break
        if not ok:
            print(f"  [drop day={day}] bad shape: {c}")
            continue

        if tool == "set_price":
            d = args["dish"]
            info = menu.get(d)
            if not info:
                print(f"  [drop day={day}] unknown active dish: {d}")
                continue
            lo, hi = info.get("price_min"), info.get("price_max")
            if lo is not None and hi is not None:
                p = float(args["price"])
                args["price"] = round(max(lo, min(hi, p)), 2)

        elif tool == "set_staff_level":
            args["level"] = max(3, min(15, int(args["level"])))

        elif tool == "set_marketing_spend":
            args["amount"] = max(0, min(500, float(args["amount"])))

        elif tool == "place_order":
            sup = suppliers.get(args["supplier"])
            if not sup:
                print(f"  [drop day={day}] unknown supplier: {args['supplier']}")
                continue
            prices = sup.get("prices_eur_per_kg") or {}
            if args["ingredient"] not in prices:
                print(f"  [drop day={day}] {args['supplier']} doesn't sell {args['ingredient']}")
                continue
            min_kg = sup.get("min_order_kg") or 0
            if float(args["quantity_kg"]) < min_kg:
                args["quantity_kg"] = float(min_kg)

        elif tool == "set_menu":
            dishes = [d for d in args["dishes"] if d in all_dishes]
            if len(dishes) < 5:
                print(f"  [drop day={day}] set_menu has <5 valid dishes: {dishes}")
                continue
            args["dishes"] = dishes

        elif tool == "offer_daily_special":
            if args["dish"] not in menu:
                print(f"  [drop day={day}] daily special not on active menu: {args['dish']}")
                continue

        elif tool == "save_notes":
            args["text"] = args["text"][:4000]

        cleaned.append({"tool": tool, "args": args})

    return cleaned


def strategy_smart(observation: dict, day: int) -> list[dict]:
    summary = _summarize_observation_v2(observation)
    user_msg = f"Day {day}/30. Observation:\n\n{json.dumps(summary, indent=2)}"

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_SMART},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
        content = response.choices[0].message.content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[1] if "\n" in content else content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

        tool_calls = json.loads(content)
        if not isinstance(tool_calls, list):
            tool_calls = []
        cleaned = _sanitize_tool_calls(tool_calls, summary, day)
    except Exception as e:
        print(f"  LLM error on day {day}: {str(e)[:120]}")
        cleaned = []

    extras = _safety_net_orders(summary, cleaned)
    if extras:
        print(f"  [safety day={day}] auto-orders: {[ (e['args']['ingredient'], e['args']['quantity_kg']) for e in extras ]}")
    return cleaned + extras


if __name__ == "__main__":
    if not (os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")):
        print("Set OPENAI_API_KEY or ANTHROPIC_API_KEY first.")
        print(f"Using model: {MODEL} (override with AGENT_MODEL env var)")
        sys.exit(1)
    print(f"Using model: {MODEL}")
    result = run_game(strategy_smart, team_name="Et_al_Agents", seed=42)
