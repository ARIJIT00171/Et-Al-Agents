"""Build the Et Al Agents pitch deck (7 slides, ~5 min).

Run from sim-starterkit-main root:
    .venv/Scripts/python.exe presentation/build_deck.py
Produces: presentation/Et_Al_Agents.pptx
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
NAVY = RGBColor(0x0F, 0x17, 0x2A)        # background dark
SLATE = RGBColor(0x1E, 0x29, 0x3B)       # card bg
SLATE_2 = RGBColor(0x33, 0x41, 0x55)     # card bg lighter
CYAN = RGBColor(0x06, 0xB6, 0xD4)        # primary accent
CYAN_DIM = RGBColor(0x0E, 0x74, 0x90)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)       # "shipped" accent
EMERALD = RGBColor(0x10, 0xB9, 0x81)     # success accent
ROSE = RGBColor(0xE1, 0x1D, 0x48)        # warning
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
MUTED = RGBColor(0x94, 0xA3, 0xB8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEADER_FONT = "Calibri"
BODY_FONT = "Calibri"
MONO_FONT = "Consolas"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, x, y, w, h, text, *, font=BODY_FONT, size=14, bold=False,
             color=LIGHT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_rect(slide, x, y, w, h, fill, line=None, line_w=None, shadow=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                    Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        if line_w:
            shape.line.width = Pt(line_w)
    shape.shadow.inherit = False
    return shape


def add_rounded(slide, x, y, w, h, fill, line=None, line_w=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                    Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        if line_w:
            shape.line.width = Pt(line_w)
    shape.shadow.inherit = False
    return shape


def add_arrow(slide, x1, y1, x2, y2, color=CYAN, weight=2.5):
    """Draw an arrow (line shape) from (x1,y1) to (x2,y2). All in inches."""
    conn = slide.shapes.add_connector(1,  # STRAIGHT
                                       Inches(x1), Inches(y1),
                                       Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(weight)
    # arrow head
    line_elem = conn.line._get_or_add_ln()
    from pptx.oxml.ns import qn
    from lxml import etree
    headEnd = etree.SubElement(line_elem, qn('a:headEnd'))
    tailEnd = etree.SubElement(line_elem, qn('a:tailEnd'))
    tailEnd.set('type', 'triangle')
    tailEnd.set('w', 'med')
    tailEnd.set('h', 'med')
    return conn


def add_bullets(slide, x, y, w, h, items, *, size=14, color=LIGHT, bullet_color=CYAN,
                line_spacing=1.15, font=BODY_FONT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    tf.margin_right = Emu(0)
    tf.margin_top = Emu(0)
    tf.margin_bottom = Emu(0)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        # bullet glyph
        r_bul = p.add_run()
        r_bul.text = "▸  "
        r_bul.font.name = font
        r_bul.font.size = Pt(size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = bullet_color
        # body
        if isinstance(item, tuple):
            head, tail = item
            r1 = p.add_run()
            r1.text = head
            r1.font.name = font
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = LIGHT
            r2 = p.add_run()
            r2.text = "  " + tail
            r2.font.name = font
            r2.font.size = Pt(size)
            r2.font.color.rgb = MUTED
        else:
            r = p.add_run()
            r.text = item
            r.font.name = font
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def slide_header(slide, kicker, title):
    # kicker label
    add_text(slide, 0.5, 0.35, 9, 0.3, kicker.upper(),
             font=HEADER_FONT, size=11, bold=True, color=CYAN)
    # title
    add_text(slide, 0.5, 0.62, 9, 0.7, title,
             font=HEADER_FONT, size=30, bold=True, color=LIGHT)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =====================================================================
    # SLIDE 1 — Title
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)

    # left accent bar
    add_rect(s, 0, 0, 0.25, 7.5, CYAN)

    # kicker
    add_text(s, 1.0, 2.1, 11, 0.4, "RESTBENCH HACKATHON · PROSUS",
             font=HEADER_FONT, size=13, bold=True, color=CYAN)

    # main title
    add_text(s, 1.0, 2.55, 11, 1.2, "Et Al Agents",
             font=HEADER_FONT, size=64, bold=True, color=LIGHT)

    # subtitle
    add_text(s, 1.0, 3.85, 11, 0.8,
             "A signal-driven, persistence-backed agent for restaurant management.",
             font=HEADER_FONT, size=22, color=MUTED)

    # tagline cards
    cards = [
        ("Layer 1", "File-backed memory\n+ cross-game priors", EMERALD),
        ("Layer 2", "13 observation signals\nwired into state", EMERALD),
        ("Layer 3", "Deterministic rules\n(in-progress)", AMBER),
        ("Layer 4", "Narrow-scope LLM\n(in-progress)", AMBER),
    ]
    card_w, card_h, gap = 2.6, 1.4, 0.2
    total = 4 * card_w + 3 * gap
    start_x = (13.333 - total) / 2
    for i, (label, body, accent) in enumerate(cards):
        x = start_x + i * (card_w + gap)
        add_rect(s, x, 5.4, card_w, card_h, SLATE)
        add_rect(s, x, 5.4, card_w, 0.08, accent)  # top accent
        add_text(s, x + 0.18, 5.55, card_w - 0.36, 0.35, label,
                 font=HEADER_FONT, size=13, bold=True, color=accent)
        add_text(s, x + 0.18, 5.92, card_w - 0.36, 0.85, body,
                 font=BODY_FONT, size=12, color=LIGHT)

    # =====================================================================
    # SLIDE 2 — The challenge & current state
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Problem", "Score = profit − penalties. Penalties dominate.")

    # left: penalty breakdown (visual)
    add_text(s, 0.5, 1.7, 6, 0.4,
             "WHERE OUR €10k MEAN SCORE LEAKS",
             font=HEADER_FONT, size=12, bold=True, color=MUTED)

    # bar-chart style horizontal bars
    bars = [
        ("Walkout penalty", 2820, ROSE, "dominant"),
        ("Stockout days (lost cov.)", 2200, ROSE, "1–3 per run"),
        ("Reputation penalty", 1400, AMBER, "spirals fast"),
        ("Waste penalty", 150, EMERALD, "small / OK"),
    ]
    max_val = max(b[1] for b in bars)
    bar_x, bar_y = 0.5, 2.2
    bar_w_max = 5.5
    for i, (label, val, color, tag) in enumerate(bars):
        y = bar_y + i * 0.75
        add_text(s, bar_x, y, 3.5, 0.3, label,
                 font=BODY_FONT, size=13, bold=True, color=LIGHT)
        w = bar_w_max * (val / max_val)
        add_rect(s, bar_x, y + 0.35, w, 0.32, color)
        add_text(s, bar_x + w + 0.1, y + 0.32, 1.6, 0.32,
                 f"€{val:,}", font=BODY_FONT, size=12, bold=True, color=LIGHT)
        add_text(s, bar_x + 3.6, y + 0.02, 2.5, 0.3, tag,
                 font=BODY_FONT, size=11, italic=True, color=MUTED, align=PP_ALIGN.RIGHT)

    # right: stat callout cards
    rx = 7.0
    add_text(s, rx, 1.7, 6, 0.4, "STARTING POINT",
             font=HEADER_FONT, size=12, bold=True, color=MUTED)

    stats = [
        ("€10k", "Mean score across\n4 scenarios × 3 seeds"),
        ("13", "Observation fields\nignored by v3 agent"),
        ("€26k", "Leaderboard top score\non renovation"),
    ]
    for i, (big, sub) in enumerate(stats):
        y = 2.2 + i * 1.55
        add_rect(s, rx, y, 5.8, 1.35, SLATE)
        add_rect(s, rx, y, 0.08, 1.35, CYAN)
        add_text(s, rx + 0.3, y + 0.15, 2.3, 0.9, big,
                 font=HEADER_FONT, size=42, bold=True, color=CYAN, anchor=MSO_ANCHOR.MIDDLE)
        add_text(s, rx + 2.8, y + 0.22, 2.9, 1, sub,
                 font=BODY_FONT, size=13, color=LIGHT, anchor=MSO_ANCHOR.MIDDLE)

    # =====================================================================
    # SLIDE 3 — 4-Layer Architecture
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Architecture", "4 layers. Bottom-up. Layers 1+2 shipped.")

    # Layered stack: 4 horizontal bands, narrow → wide
    bands = [
        # (label, title, blurb, accent, status)
        ("Layer 4", "LLM (narrow scope)",
         "Price fine-tune · daily special · happy hour timing · save_notes (structured)",
         AMBER, "Next"),
        ("Layer 3", "Deterministic rules",
         "delivery_days-aware reorder · DOW staff floors · tiered safety · endgame protocol",
         AMBER, "Next"),
        ("Layer 2", "Signal extraction",
         "13 obs fields → state · Bayesian supplier reliability · alert-keyword scenario inference",
         EMERALD, "Shipped"),
        ("Layer 1", "Persistence",
         "Per-game state.json · day_NN.json · decisions.jsonl · cross-game priors",
         EMERALD, "Shipped"),
    ]
    band_x = 1.5
    band_w = 10.3
    band_h = 0.95
    gap = 0.18
    start_y = 1.7
    for i, (label, title, blurb, accent, status) in enumerate(bands):
        y = start_y + i * (band_h + gap)
        # band card
        add_rect(s, band_x, y, band_w, band_h, SLATE)
        # left status strip
        add_rect(s, band_x, y, 0.18, band_h, accent)
        # layer label
        add_text(s, band_x + 0.4, y + 0.12, 1.4, 0.35, label,
                 font=HEADER_FONT, size=14, bold=True, color=accent)
        # status pill
        pill_color = EMERALD if status == "Shipped" else AMBER
        add_rounded(s, band_x + band_w - 1.25, y + 0.18, 1.05, 0.4, pill_color)
        add_text(s, band_x + band_w - 1.25, y + 0.18, 1.05, 0.4, status,
                 font=HEADER_FONT, size=11, bold=True, color=NAVY,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        # title
        add_text(s, band_x + 1.9, y + 0.1, 7.8, 0.4, title,
                 font=HEADER_FONT, size=16, bold=True, color=LIGHT)
        # blurb
        add_text(s, band_x + 1.9, y + 0.48, 7.8, 0.45, blurb,
                 font=BODY_FONT, size=11, color=MUTED)

    # footer line
    add_text(s, 0.5, 6.7, 12.3, 0.4,
             "Each layer is independent. Layers 3 + 4 will read from state populated by Layers 1 + 2 — no scenario name is ever hardcoded.",
             font=BODY_FONT, size=12, italic=True, color=CYAN, align=PP_ALIGN.CENTER)

    # =====================================================================
    # SLIDE 4 — Per-turn flowchart (technical centerpiece)
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Per-turn flow", "strategy(observation, day) — 30 days × 10 phases")

    # Vertical flowchart of 10 boxes with arrows
    # 2 columns, 5 rows each, with arrows between
    nodes = [
        # (x, y, w, h, title, body, kind)
        # Left column
        (0.5, 1.6, 3.0, 0.75, "1. Parse obs", "JSON → dict\nfallback on error", "in"),
        (0.5, 2.55, 3.0, 0.75, "2. Layer 1", "get_or_create_game()\nrebind _state", "l1"),
        (0.5, 3.5, 3.0, 0.75, "3. Layer 2", "update_signals()\n13 extractors → state", "l2"),
        (0.5, 4.45, 3.0, 0.75, "4. Legacy", "update_history()\nDOW + dish_sales", "core"),
        (0.5, 5.4, 3.0, 0.75, "5. Rules", "rule_reorder\nbankruptcy_guard", "core"),
        # Right column
        (5.0, 1.6, 3.0, 0.75, "6. LLM call", "litellm w/ signal\ndigest in prompt", "core"),
        (5.0, 2.55, 3.0, 0.75, "7. Merge", "rule + llm,\nbankruptcy lock-in", "core"),
        (5.0, 3.5, 3.0, 0.75, "8. Sanitize", "validate · clamp ·\ncase-correct", "core"),
        (5.0, 4.45, 3.0, 0.75, "9. Persist", "state.json\nday_NN.json\ndecisions.jsonl", "l1"),
        (5.0, 5.4, 3.0, 0.75, "10. Return", "{tool, args}[]\nto runner", "out"),
    ]
    kind_colors = {
        "in": CYAN_DIM, "l1": EMERALD, "l2": EMERALD,
        "core": SLATE_2, "out": CYAN_DIM,
    }
    for (x, y, w, h, title, body, kind) in nodes:
        accent = kind_colors[kind]
        add_rect(s, x, y, w, h, SLATE)
        add_rect(s, x, y, 0.1, h, accent)
        add_text(s, x + 0.22, y + 0.08, w - 0.4, 0.3, title,
                 font=HEADER_FONT, size=13, bold=True, color=accent)
        add_text(s, x + 0.22, y + 0.36, w - 0.4, 0.42, body,
                 font=BODY_FONT, size=10, color=LIGHT)

    # Arrows: 1→2→3→4→5 (down), 5→6 (right), 6→7→8→9→10 (down)
    arrow_xs = [(3.5/2 + 0.5, 0.5 + 3.0/2)]  # not used directly
    for i in range(4):
        # left column down arrows
        y1 = 1.6 + i * 0.95 + 0.75
        y2 = 1.6 + (i + 1) * 0.95
        add_arrow(s, 0.5 + 1.5, y1, 0.5 + 1.5, y2)
    # 5 → 6 (crossover)
    add_arrow(s, 0.5 + 3.0, 5.4 + 0.375, 5.0, 1.6 + 0.375, color=AMBER, weight=2.5)
    for i in range(4):
        # right column down arrows
        y1 = 1.6 + i * 0.95 + 0.75
        y2 = 1.6 + (i + 1) * 0.95
        add_arrow(s, 5.0 + 1.5, y1, 5.0 + 1.5, y2)

    # Right-side panel: what _state grows to look like
    px = 9.0
    add_rect(s, px, 1.6, 3.85, 5.55, SLATE)
    add_rect(s, px, 1.6, 3.85, 0.08, AMBER)
    add_text(s, px + 0.2, 1.78, 3.5, 0.35, "STATE GROWS PER TURN",
             font=HEADER_FONT, size=12, bold=True, color=AMBER)
    state_items = [
        "covers_by_dow",
        "dish_sales",
        "kitchen_bottleneck_log",
        "dishes_unavailable_log",
        "ingredient_safety_bump",
        "supplier_reliability (Beta)",
        "reviews_rolling_avg",
        "customer_trend_log",
        "scenario_flags + TTL",
        "reputation_trajectory",
        "cost_breakdown_log",
        "alerts_seen",
    ]
    for i, item in enumerate(state_items):
        y = 2.2 + i * 0.4
        add_text(s, px + 0.3, y, 0.2, 0.3, "▸",
                 font=MONO_FONT, size=12, bold=True, color=CYAN)
        add_text(s, px + 0.55, y, 3.2, 0.3, item,
                 font=MONO_FONT, size=11, color=LIGHT)

    # =====================================================================
    # SLIDE 5 — Layer 1 deep dive (persistence)
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Layer 1 — Persistence", "File-backed memory · cross-game learning")

    # Left half: file tree
    add_rect(s, 0.5, 1.65, 6.0, 5.4, SLATE)
    add_rect(s, 0.5, 1.65, 6.0, 0.08, EMERALD)
    add_text(s, 0.7, 1.85, 5.5, 0.4, "ON-DISK LAYOUT",
             font=HEADER_FONT, size=12, bold=True, color=EMERALD)

    tree_lines = [
        ("logs/", LIGHT, True),
        ("├─ priors/                      ", AMBER, True),
        ("│   ├─ dow_covers_by_fingerprint.json", MUTED, False),
        ("│   ├─ supplier_reliability.json    ", MUTED, False),
        ("│   ├─ dish_demand_share.json       ", MUTED, False),
        ("│   ├─ alert_lexicon.json           ", MUTED, False),
        ("│   └─ scenario_strategies.json     ", MUTED, False),
        ("└─ games/<game_id>/             ", CYAN, True),
        ("    ├─ meta.json   (once)        ", MUTED, False),
        ("    ├─ state.json  (each turn)   ", MUTED, False),
        ("    ├─ day_NN.json (per day)     ", MUTED, False),
        ("    ├─ decisions.jsonl (audit)   ", MUTED, False),
        ("    └─ summary.json (at end)     ", MUTED, False),
    ]
    for i, (line, color, bold) in enumerate(tree_lines):
        y = 2.35 + i * 0.32
        add_text(s, 0.75, y, 5.7, 0.3, line,
                 font=MONO_FONT, size=11, bold=bold, color=color)

    # Right half: what it enables
    add_text(s, 7.0, 1.7, 6, 0.4, "WHAT IT ENABLES",
             font=HEADER_FONT, size=12, bold=True, color=MUTED)

    enables = [
        ("Game-scoped state",
         "Fixed: module-level _state was leaking across seed/scenario eval loops."),
        ("Audit trail",
         "Every action gets a _source tag (rule_reorder, llm, bankruptcy_guard, fallback)."),
        ("Bayesian priors",
         "Beta(α=delivered, β=shorted) per supplier, merged across games. New games start informed."),
        ("Scenario fingerprint",
         "SHA-256 of day-1 obs. Groups runs of same (scenario, seed) for DOW-cover priors."),
        ("Atomic writes",
         "Temp + rename. No half-written JSON on crash. Try/finally around run_game."),
    ]
    for i, (head, tail) in enumerate(enables):
        y = 2.2 + i * 0.95
        add_rect(s, 7.0, y, 5.85, 0.85, SLATE)
        add_rect(s, 7.0, y, 0.08, 0.85, EMERALD)
        add_text(s, 7.2, y + 0.08, 5.6, 0.32, head,
                 font=HEADER_FONT, size=13, bold=True, color=LIGHT)
        add_text(s, 7.2, y + 0.42, 5.6, 0.42, tail,
                 font=BODY_FONT, size=10.5, color=MUTED)

    # =====================================================================
    # SLIDE 6 — Layer 2 deep dive (signals)
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Layer 2 — Signal extraction", "13 obs fields → derived state · zero hardcoded scenarios")

    # Left: signal → effect table-ish list
    add_text(s, 0.5, 1.65, 6, 0.35, "WHAT WE WIRED UP",
             font=HEADER_FONT, size=12, bold=True, color=MUTED)

    signals = [
        ("dishes_unavailable_at", "→ +0.05 safety / lost hour (decays 50%/day)"),
        ("kitchen_bottleneck_hours", "→ staff-up signal (Layer 3 will consume)"),
        ("hourly_covers + util_peak", "→ capacity-bound vs demand-bound detection"),
        ("substitution_count", "→ near-stockout warning"),
        ("delivery_history", "→ Beta(α, β) supplier reliability w/ snapshot delta"),
        ("recent_reviews.stars", "→ 8-review rolling avg, leading rep indicator"),
        ("customer_trend", "→ in_decline(2) → recovery mode trigger"),
        ("alerts (regex)", "→ scenario_flags + 5-day TTL"),
        ("weather_forecast", "→ accuracy-weighted (85/70/55%) demand projection"),
        ("cost_breakdown", "→ runway / avg_daily_cost(window)"),
        ("reputation_band", "→ degraded() detector (vs 5-day max)"),
    ]
    for i, (field, effect) in enumerate(signals):
        y = 2.05 + i * 0.42
        add_text(s, 0.5, y, 3.4, 0.3, field,
                 font=MONO_FONT, size=11, bold=True, color=CYAN)
        add_text(s, 3.95, y, 4.0, 0.3, effect,
                 font=BODY_FONT, size=11, color=LIGHT)

    # Right: the 2 technical highlights
    rx = 8.5
    add_text(s, rx, 1.65, 4.5, 0.35, "TECHNICAL HIGHLIGHTS",
             font=HEADER_FONT, size=12, bold=True, color=MUTED)

    # Highlight 1: Bayesian supplier reliability
    add_rect(s, rx, 2.05, 4.4, 2.4, SLATE)
    add_rect(s, rx, 2.05, 0.08, 2.4, AMBER)
    add_text(s, rx + 0.2, 2.18, 4.0, 0.35,
             "Bayesian supplier reliability",
             font=HEADER_FONT, size=13, bold=True, color=AMBER)
    add_text(s, rx + 0.2, 2.55, 4.05, 1.8,
             "delivery_history → α += delivered_kg,\n"
             "β += (ordered − delivered).\n\n"
             "Posterior mean = α / (α + β).\n"
             "Snapshot-delta avoids double-count\n"
             "on the 14-day rolling window.\n\n"
             "Merged across games at end-of-game.",
             font=MONO_FONT, size=10.5, color=LIGHT)

    # Highlight 2: Regex scenario inference
    add_rect(s, rx, 4.7, 4.4, 2.45, SLATE)
    add_rect(s, rx, 4.7, 0.08, 2.45, AMBER)
    add_text(s, rx + 0.2, 4.83, 4.0, 0.35,
             "Scenario inference (regex)",
             font=HEADER_FONT, size=13, bold=True, color=AMBER)
    add_text(s, rx + 0.2, 5.2, 4.05, 1.9,
             "5 keyword patterns on alerts text:\n"
             " supply_warning · capacity_constrained\n"
             " demand_surge · cost_inflation\n"
             " weather_warning\n\n"
             "Each match → flag + 5-day TTL.\n"
             "Handles hidden scenarios — no\n"
             "scenario name ever hardcoded.",
             font=MONO_FONT, size=10.5, color=LIGHT)

    # =====================================================================
    # SLIDE 7 — Roadmap & expected impact
    # =====================================================================
    s = prs.slides.add_slide(blank)
    set_bg(s, NAVY)
    slide_header(s, "Roadmap", "From €10k mean to €22k+ — the impact ladder")

    # Step ladder (4 steps)
    steps = [
        ("Today", "€10k mean · €17.9k best",
         "v3 agent · rule reorder + LLM ·\n13 obs fields ignored", EMERALD, "Shipped"),
        ("Now", "Layer 1 + Layer 2",
         "persistence · audit · signal extraction ·\nBayesian priors · scenario flags", EMERALD, "Shipped"),
        ("Next", "Layer 3 rules",
         "delivery_days math · DOW staff floor ·\ntiered safety · endgame protocol", AMBER, "1-2 days"),
        ("Then", "Layer 4 LLM",
         "narrow scope · enriched context ·\nforward planning · structured notes", AMBER, "1-2 days"),
    ]
    step_w = 2.85
    step_gap = 0.25
    step_total = 4 * step_w + 3 * step_gap
    sx = (13.333 - step_total) / 2
    for i, (label, head, body, accent, eta) in enumerate(steps):
        x = sx + i * (step_w + step_gap)
        add_rect(s, x, 1.7, step_w, 3.0, SLATE)
        add_rect(s, x, 1.7, step_w, 0.1, accent)
        add_text(s, x + 0.18, 1.9, step_w - 0.36, 0.35, label,
                 font=HEADER_FONT, size=12, bold=True, color=accent)
        add_text(s, x + 0.18, 2.25, step_w - 0.36, 0.5, head,
                 font=HEADER_FONT, size=15, bold=True, color=LIGHT)
        add_text(s, x + 0.18, 2.85, step_w - 0.36, 1.4, body,
                 font=BODY_FONT, size=11, color=MUTED)
        # eta pill
        add_rounded(s, x + 0.18, 4.2, step_w - 0.36, 0.4, accent)
        add_text(s, x + 0.18, 4.2, step_w - 0.36, 0.4, eta,
                 font=HEADER_FONT, size=11, bold=True, color=NAVY,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        # arrow to next
        if i < len(steps) - 1:
            ay = 3.2
            add_arrow(s, x + step_w + 0.02, ay, x + step_w + step_gap - 0.02, ay,
                      color=CYAN, weight=3.0)

    # Bottom: expected impact table
    impact_y = 5.05
    add_rect(s, 0.7, impact_y, 11.9, 2.05, SLATE)
    add_rect(s, 0.7, impact_y, 11.9, 0.08, CYAN)
    add_text(s, 0.95, impact_y + 0.15, 11.5, 0.35,
             "EXPECTED CUMULATIVE IMPACT",
             font=HEADER_FONT, size=12, bold=True, color=CYAN)

    impact = [
        ("delivery_days arrival math",      "+€3.0k", "kills Sunday/weekend stockouts"),
        ("dishes_unavailable + supplier rel.","+€2.0k", "already wired in state"),
        ("DOW staff floor + bottleneck rule","+€1.5k", "kills walkout penalty (€766–€2.8k)"),
        ("Endgame protocol (days 27–30)",   "+€1.0k", "protects final reputation"),
        ("LLM narrowing + enriched context","+€1.5k", "kills hallucinations · richer signals"),
        ("Cross-game priors (post-Layer 3)","+€1.0k", "Day-1 already informed"),
    ]
    col_x = [0.95, 5.4, 7.2]
    for i, (lever, gain, why) in enumerate(impact):
        y = impact_y + 0.6 + i * 0.24
        add_text(s, col_x[0], y, 4.3, 0.25, lever,
                 font=BODY_FONT, size=11, color=LIGHT)
        add_text(s, col_x[1], y, 1.7, 0.25, gain,
                 font=HEADER_FONT, size=11, bold=True, color=EMERALD)
        add_text(s, col_x[2], y, 5.5, 0.25, why,
                 font=BODY_FONT, size=11, italic=True, color=MUTED)

    # Final tagline
    add_text(s, 0.5, 7.15, 12.3, 0.3,
             "Realistic target: mean €22k+ · best €26k+ · variance halved.",
             font=HEADER_FONT, size=13, bold=True, color=CYAN, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------------------
    out = Path(__file__).parent / "Et_Al_Agents.pptx"
    prs.save(str(out))
    print(f"wrote {out} ({out.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
