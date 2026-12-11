"""Write docs/diagrams/system_map.html: the system's block diagrams as static SVG.

One figure per section of docs/system_design.md, drawn by hand on a grid so labels never
collide. Run: python3 -I docs/diagrams/system_map.py
"""

from __future__ import annotations

import html
from pathlib import Path

OUT = Path(__file__).with_name("system_map.html")
E = html.escape
KINDS = ("flow", "cross", "sealed")
TAGS = {"!": "bs tg fault", "~": "bs tg harm"}


def region(kind: str, x: float, y: float, w: float, h: float, label: str) -> str:
    """A machine's area (VM, Colab, Google, Shared) with its name at the top left."""
    return (
        f'<rect class="rg {kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/>'
        f'<text class="rg-t" x="{x + 12}" y="{y + 18}">{E(label)}</text>'
    )


def area(kind: str, points: list[tuple[float, float]], label: str, at: tuple) -> str:
    """A machine's area drawn as a polygon, for an L-shaped VM."""
    pts = " ".join(f"{x},{y}" for x, y in points)
    return (
        f'<polygon class="rg {kind}" points="{pts}"/>'
        f'<text class="rg-t" x="{at[0]}" y="{at[1]}">{E(label)}</text>'
    )


def box(
    kind: str,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *sub: str,
    stack: bool = False,
    tag: str = "",
) -> str:
    """A component (kind comp or tool) or a piece of data (data, sealed).

    A sub line starting with "!" is a fault tag (red), "~" a harmless-event tag (grey).
    """
    tool = kind == "tool"
    kind = "comp" if tool else kind
    rx = min(12, h / 2) if kind in ("data", "sealed") else 3
    out = []
    if stack:
        for d in (10, 5):
            out.append(
                f'<rect class="bx {kind}" x="{x + d}" y="{y + d}" width="{w}" '
                f'height="{h}" rx="{rx}"/>'
            )
    out.append(
        f'<rect class="bx {kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}"/>'
    )
    top = y + h / 2 - len(sub) * 7.5 + 4.5
    mono = " mono" if kind in ("data", "sealed") else ""
    out.append(
        f'<text class="bt{mono}" x="{x + w / 2}" y="{top:.1f}">{E(title)}</text>'
    )
    for i, line in enumerate(sub):
        cls = TAGS.get(line[:1], "bs")
        text = "● " + line[1:] if line[:1] in TAGS else line
        out.append(
            f'<text class="{cls}" x="{x + w / 2}" y="{top + 15 * (i + 1):.1f}">'
            f"{E(text)}</text>"
        )
    if tag:
        out.append(f'<text class="tag" x="{x + w}" y="{y - 5}">{E(tag)}</text>')
    return "".join(out)


def group(x: float, y: float, w: float, h: float, label: str) -> str:
    """A frame around parts that share one role."""
    return (
        f'<rect class="grp" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
        f'<text class="grp-t" x="{x + 10}" y="{y + 15}">{E(label)}</text>'
    )


def edge(
    kind: str,
    pts: list[tuple[float, float]],
    *labels: tuple,
    both: bool = False,
    head: bool = True,
) -> str:
    """An arrow along a polyline; each label is (x, y, text[, anchor]).

    head=False draws a plain line, for a bus that fans out to several arrows.
    """
    d = " ".join(f"{x},{y}" for x, y in pts)
    ends = f' marker-end="url(#ah-{kind}-@)"' if head else ""
    if both:
        ends += f' marker-start="url(#ah-{kind}-@)"'
    out = [f'<polyline class="ed {kind}" points="{d}"{ends}/>']
    for lab in labels:
        x, y, text = lab[:3]
        anchor = lab[3] if len(lab) > 3 else "middle"
        out.append(
            f'<text class="el" x="{x}" y="{y}" text-anchor="{anchor}">{E(text)}</text>'
        )
    return "".join(out)


def svg(did: str, w: int, h: int, label: str, parts: list[str]) -> str:
    """The figure's SVG, with one arrowhead per arrow kind."""
    heads = "".join(
        f'<marker id="ah-{k}-{did}" viewBox="0 0 10 10" refX="9" refY="5" '
        f'markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" '
        f'orient="auto-start-reverse">'
        f'<path class="ah {k}" d="M0,0 L10,5 L0,10 z"/></marker>'
        for k in KINDS
    )
    body = "".join(parts).replace("-@)", f"-{did})")
    return (
        f'<svg viewBox="0 0 {w} {h}" style="--w:{w}px" role="img" '
        f'aria-label="{E(label)}">'
        f"<defs>{heads}</defs>{body}</svg>"
    )


LEGEND = {
    "vm": ("rect", "rg vm", "VM"),
    "colab": ("rect", "rg colab", "Colab"),
    "google": ("rect", "rg google", "Google"),
    "shared": ("rect", "rg shared", "shared folder"),
    "group": ("rect", "grp", "parts with one role"),
    "comp": ("rect", "bx comp", "component"),
    "stack": ("stack", "bx comp", "one copy per arm"),
    "data": ("pill", "bx data", "data, file or store"),
    "sealed": ("pill", "bx sealed", "sealed: no arm reads it"),
    "flow": ("line", "ed flow", "data or call"),
    "cross": ("line", "ed cross", "leaves the VM"),
    "sealedflow": ("line", "ed sealed", "sealed data"),
    "tagfault": ("dot", "tg fault", "a planted fault can act here"),
    "tagharm": ("dot", "tg harm", "a harmless event acts here"),
}


def legend(keys: list[str]) -> str:
    """One legend row per figure, listing only the encodings it uses."""
    items = []
    for key in keys:
        shape, cls, text = LEGEND[key]
        if shape == "dot":
            mark = f'<circle class="{cls}" cx="14" cy="8" r="4"/>'
        elif shape == "line":
            mark = f'<line class="{cls}" x1="1" y1="8" x2="27" y2="8"/>'
        elif shape == "stack":
            mark = (
                f'<rect class="{cls}" x="5" y="5" width="20" height="9" rx="2"/>'
                f'<rect class="{cls}" x="1.5" y="1.5" width="20" height="9" rx="2"/>'
            )
        else:
            rx = 5 if shape == "pill" else 2
            mark = (
                f'<rect class="{cls}" x="1.5" y="2.5" width="25" height="11" '
                f'rx="{rx}"/>'
            )
        items.append(
            '<span><svg width="28" height="16" aria-hidden="true">'
            f"{mark}</svg>{E(text)}</span>"
        )
    return f'<div class="legend">{"".join(items)}</div>'


# §1 Full system. Columns: inputs 36, fab 236, loop 500, arms 760; outside the VM 1036.
FULL = [
    area(
        "vm",
        [
            (8, 8),
            (972, 8),
            (972, 494),
            (1248, 494),
            (1248, 808),
            (364, 808),
            (364, 904),
            (8, 904),
        ],
        "VM",
        (20, 28),
    ),
    region("colab", 992, 242, 252, 114, "Colab"),
    region("google", 992, 372, 252, 104, "Google"),
    region("shared", 380, 820, 868, 84, "SHARED FOLDER · GITCLONE/AI_SEMI/RESULTS"),
    # Job start and block state
    box("data", 36, 56, 140, 40, "job file"),
    box("comp", 236, 46, 170, 60, "Job runner", "parallel arms · daily saves"),
    box(
        "data",
        754,
        46,
        192,
        60,
        "block state",
        "arm state · stores",
        "traces · sealed folder",
    ),
    edge("flow", [(176, 76), (236, 76)], (206, 58, "settings,"), (206, 70, "seed")),
    edge(
        "sealed",
        [(800, 46), (800, 26), (321, 26), (321, 46)],
        (560, 20, "continuation check, restore · block start"),
    ),
    edge(
        "sealed",
        [(300, 106), (300, 180)],
        (292, 138, "seed,", "end"),
        (292, 150, "restored fab", "end"),
    ),
    edge(
        "flow",
        [(360, 106), (360, 130), (590, 130), (590, 180)],
        (475, 124, "starts 3 arms · restored arm state"),
    ),
    edge(
        "flow",
        [(850, 150), (850, 106)],
        (858, 124, "state · run end", "start"),
        (858, 136, "stores · as written", "start"),
    ),
    edge(
        "flow",
        [(250, 106), (250, 116), (20, 116), (20, 618), (36, 618)],
        (135, 111, "job start"),
    ),
    edge(
        "flow",
        [(20, 618), (20, 863), (36, 863)],
        (26, 826, "run end", "start"),
    ),
    # Every step
    box(
        "data",
        36,
        166,
        140,
        78,
        "datasets",
        "course VM (+traces)",
        "BOSCH · SECOM",
        "WM-811K · sort",
    ),
    box("sealed", 36, 262, 140, 42, "fault plan", "seeded"),
    box(
        "comp",
        236,
        180,
        170,
        100,
        "Fab simulator",
        "one copy per arm",
        "same seed",
        stack=True,
    ),
    box(
        "comp",
        500,
        180,
        170,
        100,
        "Loop",
        "each 1 h step: due actions,",
        "advance fab, arm, rank, send",
        stack=True,
    ),
    group(760, 150, 180, 206, "ARM · ONE OF THREE"),
    box("comp", 772, 174, 156, 40, "Status quo", "waits for sort"),
    box(
        "comp",
        772,
        222,
        156,
        56,
        "Human (§3)",
        "SPC · fixed script ·",
        "commonality · checker §5",
    ),
    box("comp", 772, 286, 156, 56, "Agents (§3)", "agent team §4", "checker §5"),
    box(
        "comp",
        280,
        360,
        126,
        74,
        "Engineer",
        "one per machine",
        "inspection 2 h",
        "gauge study 4 h",
    ),
    box(
        "comp",
        500,
        360,
        180,
        62,
        "Ranker (WM2, §3)",
        "leads by wafers saved",
        "refits at most daily",
    ),
    box("comp", 780, 410, 140, 48, "LLM cache", "by request hash"),
    box(
        "comp",
        1036,
        274,
        196,
        66,
        "Colab GPU",
        "L4 · learned model fits",
        "views + traces to the fit cut",
    ),
    box("comp", 1046, 410, 150, 48, "Gemini", "via the agy CLI"),
    edge("flow", [(176, 205), (236, 205)], (206, 188, "dataset"), (206, 199, "rows")),
    edge(
        "flow",
        [(540, 180), (540, 160), (390, 160), (390, 180)],
        (465, 154, "metrology, reroutes, wet cleans"),
    ),
    edge(
        "sealed", [(176, 274), (236, 274)], (206, 257, "planted"), (206, 268, "faults")
    ),
    edge(
        "flow",
        [(416, 214), (500, 214)],
        (458, 196, "released rows,"),
        (458, 207, "verdicts"),
        (458, 230, "each step"),
    ),
    edge(
        "flow",
        [(680, 200), (760, 200)],
        (720, 184, "new rows,"),
        (720, 195, "verdicts"),
    ),
    edge(
        "flow",
        [(760, 250), (680, 250)],
        (720, 266, "requests,"),
        (720, 277, "thinking time"),
    ),
    edge(
        "flow",
        [(500, 262), (446, 262), (446, 397), (406, 397)],
        (440, 322, "inspection", "end"),
        (440, 333, "request", "end"),
    ),
    edge(
        "flow",
        [(343, 360), (343, 290)],
        (337, 322, "timed hold,", "end"),
        (337, 333, "inspection", "end"),
    ),
    edge("flow", [(560, 290), (560, 360)], (552, 328, "leads, rows", "end")),
    edge(
        "flow",
        [(630, 360), (630, 290)],
        (636, 314, "ranked leads,", "start"),
        (636, 325, "protective", "start"),
        (636, 336, "requests", "start"),
    ),
    edge(
        "flow",
        [(680, 391), (720, 391), (720, 326), (772, 326)],
        (726, 372, "what-if", "start"),
        (726, 383, "tool", "start"),
        both=True,
    ),
    edge(
        "flow",
        [(850, 342), (850, 410)],
        (858, 378, "prompts, replies", "start"),
        (858, 389, "each turn", "start"),
        both=True,
    ),
    edge(
        "cross",
        [(920, 434), (1046, 434)],
        (983, 425, "prompts, replies"),
        (983, 451, "on a cache miss"),
        both=True,
    ),
    edge(
        "cross",
        [(928, 307), (1036, 307)],
        (982, 286, "learned fit,"),
        (982, 297, "new traces"),
        (982, 323, "fitted state"),
        both=True,
    ),
    # Files written while the run goes
    box("sealed", 236, 506, 170, 36, "sealed truth"),
    box("data", 500, 470, 180, 36, "rows.jsonl.gz"),
    box("data", 500, 516, 180, 36, "events.jsonl"),
    edge("sealed", [(254, 290), (254, 506)], (260, 480, "run end", "start")),
    edge("flow", [(500, 272), (476, 272), (476, 488), (500, 488)]),
    edge(
        "flow",
        [(500, 272), (476, 272), (476, 534), (500, 534)],
        (482, 456, "each step", "start"),
    ),
    # Run end
    box("data", 36, 600, 140, 36, "provenance.json"),
    box(
        "comp",
        380,
        620,
        170,
        66,
        "Scorer",
        "wafers lost, false leads, $",
        "run end, by the Job runner",
    ),
    box("data", 380, 730, 170, 36, "costs.toml"),
    box("data", 600, 635, 150, 36, "score.json"),
    box(
        "comp",
        800,
        620,
        160,
        66,
        "Explorer export",
        "one file per run",
        "run end, after the scorer",
    ),
    box("data", 1010, 635, 170, 36, "explorer_run.json"),
    box(
        "comp",
        1010,
        720,
        170,
        62,
        "Demo app",
        "replays a run locally",
        "no LLM calls",
    ),
    edge("sealed", [(311, 542), (311, 653), (380, 653)]),
    edge("flow", [(520, 552), (520, 620)]),
    edge("flow", [(465, 730), (465, 686)], (471, 712, "prices", "start")),
    edge("flow", [(550, 653), (600, 653)]),
    edge("flow", [(750, 653), (800, 653)]),
    edge("flow", [(680, 488), (700, 488), (700, 592), (860, 592), (860, 620)]),
    edge("flow", [(680, 534), (700, 534), (700, 592), (860, 592), (860, 620)]),
    edge("sealed", [(236, 524), (216, 524), (216, 780), (880, 780), (880, 686)]),
    edge("flow", [(106, 636), (106, 800), (920, 800), (920, 686)]),
    edge("flow", [(960, 653), (1010, 653)]),
    edge("flow", [(1095, 671), (1095, 720)], (1101, 699, "on demand", "start")),
    # Automatic move to shared folder and explorer build
    box(
        "comp",
        36,
        834,
        290,
        58,
        "Auto move (§9)",
        "copied, verified byte for byte",
        "VM copy set aside",
    ),
    box("data", 404, 842, 220, 50, "runs/<id>/", "finished run + logs"),
    box("comp", 664, 842, 240, 50, "Explorer build", "adds the run to a new page"),
    box("data", 944, 842, 280, 50, "explorer page", "a folder per build · one link"),
    edge("cross", [(326, 867), (404, 867)], (365, 859, "copy")),
    edge("flow", [(624, 867), (664, 867)]),
    edge("flow", [(904, 867), (944, 867)]),
]

# What an arm sees in §2, in order; trace_stats is released when [traces] enabled.
VIEWS = [
    ("lot history", "as each step ends"),
    ("deposition", "at the step's end"),
    ("sensor", "at the step's end"),
    ("trace summaries", "40 step stats", "at etch's end"),
    ("litho", "at the step's end"),
    ("metrology", "2–6 h after its step"),
    ("defect", "1–3 h after etch"),
    ("sort", "120–168 h after etch"),
    ("maintenance", "when it happens"),
]

# §2 Fab simulator. Machines in one row (y 142), helpers below (y 300), views at y 486.
FAB = [
    region("vm", 8, 8, 1214, 700, "VM"),
    # Inputs above their machines
    box("data", 40, 20, 130, 88, "harmless events", "on by default"),
    box(
        "data",
        210,
        20,
        130,
        88,
        "SECOM",
        "real, 8 features",
        "each dep tool walks",
        "rows in time order",
    ),
    box("sealed", 380, 20, 130, 88, "fault plan", "6 types, seeded", "0.5–4 nm CD"),
    box(
        "data",
        542,
        20,
        148,
        88,
        "course VM",
        "synthetic (Module 7)",
        "etch runs · 465 litho CDs",
        "1 Hz profile of 60 wafers",
        "& its noise SDs",
    ),
    box(
        "data",
        700,
        20,
        136,
        88,
        "BOSCH",
        "real (70 wafers)",
        "post-clean offsets on",
        "first 10 wafers",
    ),
    box(
        "data",
        870,
        20,
        130,
        88,
        "WM-811K",
        "real, 3,770 maps",
        "a pattern map",
        "per defect fault",
    ),
    box(
        "data",
        1040,
        20,
        130,
        88,
        "sort generator",
        "synthetic",
        "parametrics:",
        "Vt offset, leakage",
    ),
    group(24, 120, 1162, 326, "LINE · ONE COPY PER ARM"),
    edge("flow", [(105, 108), (105, 120)], (111, 118, "grey tags", "start")),
    edge("sealed", [(445, 108), (445, 120)], (451, 118, "red tags", "start")),
    edge("flow", [(275, 108), (275, 150)]),
    edge("flow", [(616, 108), (616, 142)]),
    edge("flow", [(565, 108), (565, 132), (480, 132), (480, 150)]),
    edge("flow", [(768, 108), (768, 142)]),
    edge("flow", [(935, 108), (935, 150)]),
    edge("flow", [(1105, 108), (1105, 150)]),
    # Machines, in process order
    box(
        "comp",
        40,
        150,
        130,
        96,
        "Lot start",
        "25 wafers a lot",
        "≈27 a day, Poisson",
        "~mix switch, products",
    ),
    box(
        "comp",
        210,
        150,
        130,
        96,
        "Deposition",
        "3 tools, each",
        "prefers a chamber",
        "film from a SECOM",
        "feature (assumed)",
    ),
    box(
        "comp",
        380,
        150,
        130,
        96,
        "Litho",
        "3 scanners",
        "one wafer at a time",
        "!scanner drift",
    ),
    box(
        "comp",
        546,
        142,
        288,
        106,
        "Etch",
        "4 tools × 2 chambers, single-wafer",
        "CD = mean × (1 + etch + scanner shift)",
        "!bad chamber · confounded tool pair",
        "~drift · post-clean shift · recipes",
        "~recalibration (1-sensor offset)",
    ),
    box(
        "comp",
        870,
        150,
        130,
        96,
        "Defect inspection",
        "slots 2, 7, 12, 17, 22",
        "32×32 map",
    ),
    box(
        "comp",
        1040,
        150,
        130,
        96,
        "Sort",
        "120–168 h after etch",
        "pass: CD 45 ± 2 nm",
        "and die yield ≥ 80%",
    ),
    edge("flow", [(170, 198), (210, 198)]),
    edge("flow", [(340, 198), (380, 198)]),
    edge("flow", [(510, 198), (546, 198)]),
    edge("flow", [(834, 198), (870, 198)], (852, 190, "1–3 h")),
    edge("flow", [(1000, 198), (1040, 198)]),
    # Requests, inspection and maintenance
    box("data", 40, 300, 110, 64, "requests", "each step"),
    box(
        "comp",
        210,
        300,
        130,
        64,
        "Engineer (§1)",
        "hold, inspect 2 h",
        "gauge study 4 h",
    ),
    box(
        "comp",
        380,
        300,
        130,
        74,
        "Verdict",
        "faulty: repaired",
        "else: wrong,",
        "48 h lock",
    ),
    box(
        "comp",
        548,
        300,
        138,
        94,
        "Metrology",
        "2 gauges, 3 kinds:",
        "film: every wafer",
        "CD, depth: slots 1, 13",
        "!offset, drift (depth)",
    ),
    box(
        "comp",
        700,
        300,
        130,
        94,
        "Maintenance",
        "wet clean: 400 wafers",
        "±15%, 6 h",
        "repair 8 h",
        "!defects after clean",
    ),
    edge("flow", [(150, 332), (210, 332)], (180, 324, "inspections")),
    edge("flow", [(340, 332), (380, 332)]),
    edge(
        "flow",
        [(95, 300), (95, 270), (530, 270), (530, 332), (548, 332)],
        (312, 284, "extra readings, ≤ 20 a day"),
    ),
    edge(
        "flow",
        [(445, 374), (445, 410), (740, 410), (740, 394)],
        (734, 406, "repair", "end"),
    ),
    edge(
        "flow",
        [(70, 364), (70, 432), (790, 432), (790, 394)],
        (300, 428, "holds, reroutes, cleans"),
    ),
    edge("flow", [(290, 246), (290, 258), (615, 258)], head=False),
    edge("flow", [(460, 246), (460, 258)], head=False),
    edge(
        "flow",
        [(615, 248), (615, 300)],
        (621, 276, "2–6 h after", "start"),
        (621, 287, "each step", "start"),
    ),
    box(
        "data",
        866,
        260,
        180,
        114,
        "trace store",
        "1 Hz, each etched wafer",
        "100 steps × 5 sensors",
        "when traces are on",
        "course profile + noise",
        "+ a shape per etch change",
    ),
    edge("flow", [(834, 230), (850, 230), (850, 317), (866, 317)]),
    edge("flow", [(765, 300), (765, 248)], (771, 278, "wet clean, repair", "start")),
    edge(
        "flow",
        [(1060, 246), (1060, 386), (830, 386)],
        (1066, 300, "bad lot:", "start"),
        (1066, 311, "repair in 24 h", "start"),
    ),
    # What an arm sees: each value when it becomes known
    edge("flow", [(600, 446), (600, 466)]),
    edge("flow", [(99, 466), (1107, 466)], head=False),
    *[
        edge("flow", [(99 + 126 * i, 466), (99 + 126 * i, 486)])
        for i in range(len(VIEWS))
    ],
    *[box("data", 40 + 126 * i, 486, 118, 56, *v) for i, v in enumerate(VIEWS)],
    *[
        edge("flow", [(99 + 126 * i, 542), (99 + 126 * i, 562)], head=bool(i))
        for i in range(len(VIEWS))
    ],
    edge(
        "flow",
        [(1107, 562), (99, 562), (99, 610)],
        (105, 588, "released rows, each step", "start"),
    ),
    box("comp", 40, 610, 160, 56, "Loop (§1)", "hands rows to the arm"),
    box(
        "comp",
        300,
        600,
        280,
        76,
        "Derived views",
        "depth: vs target, drift-corrected",
        "film, litho CD: joined to the machine",
        "built in each arm",
    ),
    box("comp", 680, 610, 200, 56, "Arm (§3)", "charts, screens, claims"),
    box(
        "sealed",
        920,
        600,
        250,
        76,
        "sealed folder",
        "fault plan, each wafer's truth",
        "read by scorer, export,",
        "continuation check",
    ),
    edge("flow", [(200, 638), (300, 638)], (250, 630, "new rows")),
    edge("flow", [(580, 638), (680, 638)], (630, 630, "views")),
    edge("flow", [(40, 650), (16, 650), (16, 332), (40, 332)]),
    edge(
        "sealed",
        [(1186, 420), (1206, 420), (1206, 638), (1170, 638)],
        (1200, 590, "truth,", "end"),
        (1200, 601, "run end", "end"),
    ),
]

# §3 The three arms and WM2. Top row: the three arms and shared controls; below: WM2,
# which reads only the 8 core SOURCES (never trace_stats or traces).
WM2 = [
    region("vm", 8, 8, 1224, 800, "VM"),
    # Top band: the three arms and shared controls
    box(
        "comp",
        26,
        38,
        176,
        126,
        "Status quo",
        "no early inspections",
        "waits for sort p-chart",
        "repair 24 h after bad lot",
        "the dollar reference",
    ),
    group(218, 30, 524, 142, "HUMAN ARM · ROUND-ROBIN LEADS"),
    box(
        "comp",
        232,
        52,
        236,
        108,
        "SPC charts",
        "40 trace summaries, 5/40 rate,",
        "clean cycle removed",
        "(traces off: 5 sensor means)",
        "+ drift-corrected depth",
    ),
    box(
        "comp",
        482,
        52,
        246,
        108,
        "Fixed script & commonality",
        "6 core screens · 3 places",
        "summary screen · 3 places",
        "(clean cycle removed) · sort BH",
        "3 depth readings / 8 h",
    ),
    box(
        "comp",
        760,
        38,
        210,
        126,
        "Agent team (§4)",
        "2σ watch charts, monitors",
        "search → test → critic",
        "traces, summaries, ML, WM2",
    ),
    box(
        "comp",
        988,
        38,
        224,
        126,
        "Shared controls",
        "threshold rule: 0.5 wrong/wk",
        "checker (§5) · WM2 ranker",
        "1 engineer per machine",
        "24 h cool-down · 48 h lock",
    ),
    # WM2: inputs left, one ensemble member framed, uses right, stages along bottom
    box(
        "data",
        26,
        224,
        176,
        124,
        "released rows",
        "8 core sources only",
        "(never traces or summaries)",
        "routes, events, actions",
        "wafers, readings, sort",
        "all known before t",
    ),
    group(240, 200, 620, 300, "WM2 · ONE OF 5 SEEDED MEMBERS"),
    box(
        "comp",
        260,
        230,
        250,
        90,
        "A · Health",
        "16 numbers per dep tool",
        "and per etch chamber;",
        "own events only, no messages",
    ),
    box(
        "comp",
        260,
        366,
        250,
        110,
        "B · Flow, hourly",
        "starts → dep → etch:",
        "rates, routing, capacity, WIP;",
        "hold, reroute, clean move",
        "wafers; wafers conserved",
    ),
    box(
        "comp",
        590,
        230,
        250,
        90,
        "C · Lot head",
        "dep + etch (health, age)",
        "+ product + supplier →",
        "fail, depth, defects",
    ),
    box(
        "comp",
        590,
        366,
        250,
        110,
        "Wafers lost",
        "B's wafers through a machine",
        "× C's fail probability;",
        "saved = loss doing nothing",
        "− loss under the action",
    ),
    edge("flow", [(202, 275), (260, 275)], (231, 268, "events")),
    edge(
        "flow",
        [(202, 320), (226, 320), (226, 421), (260, 421)],
        (220, 370, "lot", "end"),
        (220, 381, "history", "end"),
    ),
    edge("flow", [(510, 275), (590, 275)], (550, 268, "health")),
    edge("flow", [(715, 320), (715, 366)], (721, 346, "fail probability", "start")),
    edge("flow", [(510, 421), (590, 421)], (550, 414, "wafers")),
    box(
        "data",
        930,
        230,
        240,
        84,
        "arm leads",
        "SPC, script, commonality,",
        "agent claims & monitors",
    ),
    edge("flow", [(1050, 164), (1050, 230)], (1056, 200, "leads", "start")),
    edge(
        "flow",
        [(1170, 272), (1214, 272), (1214, 582), (1200, 582)],
    ),
    box(
        "comp",
        900,
        366,
        300,
        110,
        "Ensemble",
        "mean of the 5 members:",
        "the prediction;",
        "their spread: where",
        "to take readings",
    ),
    edge("flow", [(840, 421), (900, 421)], (870, 414, "5 ×")),
    box(
        "comp",
        900,
        520,
        300,
        124,
        "Ranker uses it to",
        "rank leads by wafers saved;",
        "compare hold, reroute, clean;",
        "send protective requests",
        "(never in the status quo arm);",
        "pick wafers to read;",
        "answer what-ifs, brief",
    ),
    edge("flow", [(1050, 476), (1050, 520)]),
    box("comp", 900, 690, 140, 56, "Loop (§1)", "leads, requests"),
    box("comp", 1060, 690, 140, 56, "Agents (§4)", "answers, wake brief"),
    edge("flow", [(970, 644), (970, 690)]),
    edge("flow", [(1130, 644), (1130, 690)]),
    box(
        "comp",
        240,
        550,
        300,
        100,
        "Refits",
        "first at 48 h, then every 24 h;",
        "warm-started, 50 steps a",
        "member (200 on its first);",
        "target: 144 h open-loop rollout",
    ),
    edge(
        "flow",
        [(114, 348), (114, 600), (240, 600)],
        (120, 470, "released", "start"),
        (120, 481, "to time t", "start"),
    ),
    edge("flow", [(390, 550), (390, 500)], (396, 528, "weights", "start")),
    box(
        "data",
        590,
        550,
        250,
        100,
        "arm state (§7)",
        "the ranker's entry:",
        "every refit's weights;",
        "a prediction at t uses the",
        "latest refit before t",
    ),
    edge("flow", [(540, 600), (590, 600)], (565, 593, "kept")),
    group(24, 676, 850, 110, "WHAT PREDICTS WHEN"),
    box("comp", 40, 702, 250, 70, "Flow heuristic", "before the first fit"),
    box(
        "comp",
        330,
        702,
        250,
        70,
        "Spec links",
        "depth, CD readings through",
        "the spec (50 readings a link)",
        "until 50 lots are sorted",
    ),
    box(
        "comp",
        620,
        702,
        240,
        70,
        "Learned fail head",
        "after 50 sorted lots;",
        "scanners: CD link,",
        "gauges: bias",
    ),
    edge("flow", [(290, 737), (330, 737)], (310, 730, "48 h")),
    edge("flow", [(580, 737), (620, 737)], (600, 730, "50 lots")),
]

# §4 Agent team. Wake sources 30, wake and role input 230, roles 430, tools 662,
# what each tool reaches 930, traces and ML methods 1102; Gemini top right.
TOOL_ROWS = [126 + 64 * i for i in range(8)]
TEAM = [
    area(
        "vm",
        [(8, 8), (1088, 8), (1088, 110), (1292, 110), (1292, 722), (8, 722)],
        "VM",
        (20, 28),
    ),
    region("google", 1100, 14, 190, 84, "Google"),
    box(
        "data",
        1102,
        233,
        178,
        90,
        "trace store (§2)",
        "100 steps × 5 sensors",
        "1 Hz, each etched wafer",
        "read by Python, fit, value",
    ),
    edge("flow", [(1102, 278), (1070, 278)]),
    box(
        "comp",
        1102,
        344,
        178,
        120,
        "Course ML methods",
        "LSTM, GRU, Conv1d (traces)",
        "MLP, Ridge, GBR → depth",
        "Conv2d CNN (32×32 maps)",
        "autoencoder, PCA (T²/SPE)",
    ),
    edge("flow", [(1102, 390), (1086, 390), (1086, 292), (1070, 292)]),
    edge("flow", [(1086, 390), (1086, 534), (1070, 534)]),
    # What wakes the team
    box("data", 30, 110, 160, 44, "shift clock", "every 24 h"),
    box("data", 30, 190, 160, 44, "released rows", "from the loop, each step"),
    box("comp", 30, 270, 160, 60, "Watch charts", "2σ bars, each step"),
    box(
        "comp",
        30,
        360,
        160,
        74,
        "Monitors (§5)",
        "a confirmed fault's",
        "machine and sisters",
    ),
    box("comp", 230, 250, 150, 104, "Wake", "sweep: each shift", "trip: ≤ 28 a week"),
    edge("flow", [(110, 234), (110, 270)]),
    edge("flow", [(30, 212), (18, 212), (18, 397), (30, 397)]),
    edge("flow", [(190, 132), (305, 132), (305, 250)], (248, 126, "sweep")),
    edge("flow", [(190, 300), (230, 300)], (210, 293, "trip")),
    edge(
        "flow",
        [(190, 380), (212, 380), (212, 336), (230, 336)],
        (196, 394, "trip", "start"),
    ),
    # Role input, then the roles in order
    box(
        "data",
        230,
        400,
        150,
        120,
        "role input",
        "what woke it",
        "open claims (§5)",
        "3 recalled cases (§7)",
        "WM2 brief",
        "last five verdicts",
        "top 8 library tools",
    ),
    edge("flow", [(305, 354), (305, 400)], (311, 380, "reason", "start")),
    edge("flow", [(380, 445), (430, 445)]),
    edge("flow", [(380, 445), (410, 445), (410, 305), (430, 305)]),
    edge("flow", [(380, 445), (410, 445), (410, 165), (430, 165)]),
    box(
        "comp",
        430,
        24,
        170,
        60,
        "LLM cache",
        "≤ 128 calls a shift",
        "64,000 tokens a wake",
    ),
    box("comp", 1120, 34, 150, 50, "Gemini", "quota pause at 90%"),
    edge(
        "cross",
        [(600, 54), (1120, 59)],
        (860, 47, "prompts, replies"),
        (860, 72, "on a cache miss"),
        both=True,
    ),
    group(420, 100, 190, 408, "ROLES · IN ORDER (≤ 350 WORDS)"),
    box(
        "comp",
        430,
        124,
        170,
        84,
        "Search",
        "≤ 6 calls · own context",
        "screens views, traces,",
        "model residuals, WM2, past",
    ),
    box(
        "comp",
        430,
        264,
        170,
        84,
        "Test",
        "≤ 8 calls · lot-split fit",
        "seq. nets · virtual metrology",
        "map CNN · AE/PCA · WM2",
    ),
    box(
        "comp",
        430,
        406,
        170,
        80,
        "Critic",
        "≤ 3 calls · own context",
        "checks confound, clean,",
        "baseline · keeps/rejects",
    ),
    edge("flow", [(515, 84), (515, 100)], (507, 96, "each turn", "end"), both=True),
    edge(
        "flow",
        [(515, 208), (515, 264)],
        (523, 232, "replies, top", "start"),
        (523, 243, "compare findings", "start"),
    ),
    edge(
        "flow",
        [(515, 348), (515, 406)],
        (523, 372, "replies, top", "start"),
        (523, 383, "compare findings", "start"),
    ),
    box(
        "comp",
        415,
        540,
        200,
        60,
        "Compact",
        "80% → 20% of 65,536 window",
        "1 line of evidence per item",
    ),
    edge("flow", [(515, 540), (515, 508)], (523, 528, "at 80% of window", "start")),
    box(
        "comp",
        415,
        614,
        200,
        58,
        "Stream cap (agy)",
        "stops at 13,107 tokens",
        "cut → skip retry, trim",
    ),
    edge("flow", [(515, 614), (515, 600)]),
    # Tools, and what each reaches
    group(650, 100, 240, 540, "TOOLS"),
    *[
        box("tool", 662, y, 216, 48, name, use)
        for y, (name, use) in zip(
            TOOL_ROWS,
            [
                ("Request readings", "search · extra depth readings"),
                ("Compare", "all · change vs own past, less fleet"),
                ("Run Python", "all · Python on views & traces"),
                ("World model", "all · what-if wafers saved"),
                ("Past work", "all · earlier blocks' work, outcomes"),
                ("Set threshold", "test · moves a bar, with a reason"),
                ("Claim", "test · registers a lead or ML fit"),
                ("Review", "critic · keeps or rejects a claim"),
            ],
            strict=True,
        )
    ],
    edge("flow", [(600, 166), (650, 166)], both=True),
    edge("flow", [(600, 306), (650, 306)], (625, 298, "calls"), both=True),
    edge("flow", [(600, 446), (650, 446)], both=True),
    box("comp", 930, TOOL_ROWS[0], 140, 48, "Loop (§1)", "extra readings"),
    box("data", 930, TOOL_ROWS[1], 140, 48, "released tables", "views + summaries"),
    box("comp", 930, TOOL_ROWS[2], 140, 48, "Jail", "no network, 60 s, 4 GB"),
    box("comp", 930, TOOL_ROWS[3], 140, 48, "Ranker (WM2)", "what-if answers"),
    box("data", 930, TOOL_ROWS[4], 140, 48, "stores (§7)", "earlier blocks"),
    box("comp", 930, TOOL_ROWS[5], 140, 48, "Threshold rule", "alarm bars (§5)"),
    box(
        "comp",
        930,
        TOOL_ROWS[6],
        140,
        112,
        "Checker (§5)",
        "pending and",
        "open claims",
    ),
    *[edge("flow", [(878, y + 24), (930, y + 24)]) for y in TOOL_ROWS],
    # Outputs that leave the team
    edge(
        "flow",
        [(610, 122), (630, 122), (630, 92), (1000, 92), (1000, 126)],
        (815, 86, "thinking time, on the fab clock (+60 s a GPU fit)"),
    ),
    edge(
        "flow",
        [(110, 434), (110, 702), (1000, 702), (1000, 622)],
        (740, 696, "a monitor trip opens a claim"),
    ),
]

# §5 Claims and the checker. Claim sources 30, the claim 240, the checker 490-1070,
# then leads, verdicts and learning below.
CLAIMS = [
    region("vm", 8, 8, 1252, 708, "VM"),
    # Where claims come from
    box("comp", 30, 40, 160, 50, "Test (§4)", "claim tool"),
    box("comp", 30, 110, 160, 50, "Monitors", "a trip opens a claim"),
    box("comp", 30, 180, 160, 50, "Human (§3)", "fixed script, every 8 h"),
    box(
        "data",
        240,
        40,
        200,
        130,
        "claim",
        "a column of a view moved",
        "one way, on one entity,",
        "since a given hour;",
        "views incl. traces, summaries;",
        "value or fit + value (§6)",
    ),
    box("comp", 240, 200, 200, 50, "Critic (§4)", "review tool"),
    edge("flow", [(190, 65), (240, 65)]),
    edge("flow", [(190, 135), (240, 135)]),
    edge("flow", [(190, 205), (215, 205), (215, 158), (240, 158)]),
    edge("flow", [(340, 200), (340, 170)], (346, 190, "keeps or rejects", "start")),
    # The checker: commit, then reveal
    group(490, 30, 580, 370, "CHECKER · COMMIT, THEN REVEAL (POPPER)"),
    box("comp", 510, 60, 160, 60, "Register", "before any test data"),
    box(
        "comp",
        710,
        48,
        320,
        62,
        "Window test, each 24 h",
        "z: change vs 168 h before start, less fleet",
        "values: lots from 504 h before the start",
    ),
    box(
        "comp",
        710,
        126,
        320,
        84,
        "Null",
        "same test on peers, 336 h before the start;",
        "a model fits on data before that (when ≥ 200",
        "rows), so its null is out of sample",
    ),
    box(
        "comp",
        710,
        226,
        320,
        66,
        "Evidence",
        "p: where z falls in the null",
        "e: Vovk's calibrator, capped; E = product",
    ),
    box(
        "comp",
        510,
        210,
        160,
        90,
        "Decision",
        "accept: E ≥ 1/α",
        "reject: 120 h after a",
        "pass is possible,",
        "or 336 h at most",
    ),
    box(
        "comp",
        710,
        312,
        320,
        64,
        "Closing",
        "a verdict or repair on the machine closes",
        "its open and accepted claims",
    ),
    box("data", 1090, 50, 150, 50, "released rows", "new lots, verdicts"),
    edge("flow", [(440, 80), (510, 80)], (475, 74, "new claim")),
    edge("flow", [(670, 80), (710, 80)]),
    edge("flow", [(1090, 66), (1030, 66)]),
    edge(
        "flow",
        [(1030, 96), (1050, 96), (1050, 259), (1030, 259)],
        (1056, 180, "z", "start"),
    ),
    edge("flow", [(870, 210), (870, 226)]),
    edge("flow", [(710, 259), (670, 259)], (690, 252, "E")),
    edge(
        "flow",
        [(640, 210), (640, 150), (690, 150), (690, 100), (710, 100)],
        (634, 176, "not yet:", "end"),
        (634, 187, "next window", "end"),
    ),
    edge(
        "flow",
        [(1165, 100), (1165, 344), (1030, 344)],
        (1171, 300, "verdicts,", "start"),
        (1171, 311, "repairs", "start"),
    ),
    # Leads, the request and the verdict
    box("data", 510, 440, 160, 60, "lead", "for 72 h", "P(real) = E/(1+E)"),
    box("comp", 720, 440, 150, 60, "Ranker (WM2)", "orders the leads"),
    box("comp", 920, 440, 130, 60, "Loop (§1)", "each step"),
    box("comp", 1100, 440, 130, 60, "Engineer", "inspects;", "the fab answers"),
    box("data", 1100, 540, 130, 50, "verdict", "repaired or wrong"),
    edge("flow", [(590, 300), (590, 440)], (596, 380, "accept", "start")),
    edge(
        "flow",
        [(760, 376), (760, 420), (640, 420), (640, 440)],
        (700, 414, "ends leads"),
    ),
    edge("flow", [(670, 470), (720, 470)]),
    edge("flow", [(870, 470), (920, 470)], (895, 462, "ranked")),
    edge("flow", [(1050, 470), (1100, 470)], (1075, 462, "request")),
    edge("flow", [(1165, 500), (1165, 540)]),
    edge(
        "flow",
        [(1230, 565), (1246, 565), (1246, 75), (1240, 75)],
        (1240, 532, "released", "end"),
    ),
    # Learning from each verdict
    group(300, 610, 940, 86, "LEARNING"),
    edge("flow", [(1165, 590), (1165, 610)]),
    box("data", 320, 630, 190, 56, "case memory", "claim + verdict, for §4"),
    box("data", 530, 630, 190, 56, "tool library", "a repaired claim's code"),
    box(
        "comp",
        740,
        630,
        200,
        56,
        "Monitor",
        "from a confirmed lead:",
        "machine and sisters",
    ),
    box(
        "comp",
        960,
        630,
        200,
        56,
        "Threshold rule",
        "moves the bars (α)",
        "from the verdicts",
    ),
    edge(
        "flow",
        [(1000, 630), (1000, 590), (470, 590), (470, 255), (510, 255)],
        (464, 420, "α, the bar", "end"),
    ),
    edge(
        "flow",
        [(840, 686), (840, 706), (15, 706), (15, 135), (30, 135)],
        (22, 420, "checks every 4 h;", "start"),
        (22, 431, "a trip opens a claim", "start"),
        (22, 442, "and wakes the team", "start"),
    ),
]

# §6 Model fit path. VM on the left (claim, jail check, fit job, value, kept record),
# Colab right.
FIT = [
    region("vm", 8, 8, 864, 564, "VM"),
    region("colab", 934, 8, 298, 564, "Colab"),
    box("comp", 24, 40, 144, 56, "Test (§4)", "claim tool"),
    box(
        "data",
        204,
        34,
        184,
        68,
        "model claim",
        "fit + value code",
        "not yet registered",
    ),
    box(
        "comp",
        424,
        32,
        206,
        72,
        "Jail trial: learned?",
        "fit runs in VM jail first",
        "fit cut: 336 h before start",
    ),
    box(
        "data",
        680,
        32,
        180,
        68,
        "views & trace store",
        "released rows + 1 Hz",
        "traces to the fit cut",
    ),
    box(
        "comp",
        424,
        148,
        206,
        62,
        "Statistic",
        "no learned model:",
        "stays on VM; agent told",
    ),
    edge("flow", [(168, 68), (204, 68)]),
    edge("flow", [(388, 68), (424, 68)]),
    edge("flow", [(680, 54), (630, 54)]),
    edge("flow", [(527, 104), (527, 148)]),
    edge(
        "flow",
        [(630, 84), (655, 84), (655, 122), (730, 122), (730, 208)],
        (724, 160, "learned", "end"),
        (724, 172, "model", "end"),
    ),
    edge(
        "flow",
        [(836, 100), (836, 208)],
        (830, 156, "views +", "end"),
        (830, 168, "new traces", "end"),
    ),
    edge(
        "flow",
        [(527, 210), (527, 374), (730, 374), (730, 400)],
        (533, 292, "stays on VM CPU", "start"),
    ),
    box(
        "data",
        680,
        208,
        180,
        72,
        "fit job",
        "fit code + parquet views",
        "only new trace rows (hashed)",
        "all to the fit cut",
    ),
    box(
        "comp",
        950,
        40,
        266,
        76,
        "Start",
        "first fit, under a lock",
        "≤ 1,800 s; forward ≤ 900 s",
    ),
    box(
        "comp",
        950,
        140,
        266,
        76,
        "Versions",
        "probe numpy, pandas, scipy,",
        "scikit-learn; pin the VM's",
    ),
    box(
        "comp",
        950,
        240,
        266,
        90,
        "Fit on the L4",
        "≤ 900 s · caches trace store",
        "each fit sends new rows + hash",
    ),
    box("comp", 950, 380, 266, 56, "Runtime down", "by hand"),
    edge(
        "cross",
        [(860, 232), (882, 232), (882, 78), (950, 78)],
        (888, 156, "first fit", "start"),
        (888, 168, "starts it", "start"),
    ),
    edge("flow", [(1083, 116), (1083, 140)]),
    edge("flow", [(1083, 216), (1083, 240)]),
    edge("flow", [(1083, 330), (1083, 380)], (1089, 358, "run end", "start")),
    edge("cross", [(860, 268), (950, 268)], (905, 262, "sent")),
    box("data", 680, 300, 180, 54, "fitted state", "+ log, package versions"),
    edge("cross", [(950, 322), (860, 322)], (905, 316, "back")),
    box(
        "comp",
        680,
        400,
        180,
        80,
        "Value, in the jail",
        "trial run, then each window",
        "504 h slice (≤ 60 s CPU)",
    ),
    box(
        "comp",
        424,
        400,
        206,
        80,
        "Checker (§5)",
        "registers the claim only",
        "if the fit and trial succeed;",
        "tests each window's value;",
        "null: windows after the fit cut",
    ),
    edge("flow", [(785, 354), (785, 400)]),
    edge("flow", [(680, 435), (630, 435)]),
    box(
        "data",
        680,
        500,
        180,
        56,
        "kept record",
        "every code run, whole:",
        "inputs, outputs, state, seed",
    ),
    box("comp", 424, 500, 206, 56, "Rerun script", "reruns any kept run"),
    box("data", 204, 500, 184, 56, "reruns", "one folder per rerun"),
    edge("flow", [(770, 480), (770, 500)], (776, 494, "each run", "start")),
    edge("flow", [(680, 528), (630, 528)]),
    edge("flow", [(424, 528), (388, 528)]),
]

# §7 Memory across blocks. Block n-1's folder left, the continuation check between,
# block n right, the chain far right; save and resume along the bottom.
STORE_ROWS = [
    ("library/", "repaired claims' scripts"),
    ("cases/", "claims and verdicts"),
    ("past/", "claims, models, code, inspections"),
]
MEMORY = [
    region("vm", 8, 8, 1224, 632, "VM"),
    group(24, 30, 330, 442, "BLOCK n−1 · ITS RUN FOLDER"),
    box("data", 40, 52, 300, 34, "provenance.json"),
    box("sealed", 40, 94, 300, 42, "<arm>/sealed/", "fab state, truth"),
    box(
        "data",
        40,
        144,
        300,
        108,
        "<arm>/state.pkl",
        "method: claims, bars, charts, context;",
        "ranker: WM2 fits + refit clock;",
        "released rows, verdicts, budgets;",
        "loop queue and cool-downs",
    ),
    box("data", 40, 260, 300, 42, "<arm>/traces/", "1 Hz traces; read by later blocks"),
    *[
        box("data", 40, 310 + 50 * i, 300, 42, name, what)
        for i, (name, what) in enumerate(STORE_ROWS)
    ],
    box(
        "comp",
        410,
        24,
        220,
        84,
        "Continuation check",
        "every arm finished; same",
        "fab & methods (may enable",
        "traces for block 5)",
    ),
    edge("flow", [(340, 69), (410, 69)], (375, 63, "settings")),
    edge("sealed", [(340, 115), (380, 115), (380, 92), (410, 92)]),
    group(690, 30, 290, 442, "BLOCK n · NEXT 21 DAYS"),
    box("comp", 710, 48, 250, 44, "Job runner (§1)", "starts block n"),
    box(
        "comp",
        710,
        102,
        250,
        58,
        "Fab, each arm",
        "the line keeps running;",
        "a new sealed fault segment",
    ),
    box(
        "comp",
        710,
        170,
        250,
        132,
        "Arm, each",
        "restored where it stopped",
        "(method, WM2, rows, verdicts,",
        "loop queue, cool-downs);",
        "reads earlier blocks' traces",
    ),
    box(
        "comp",
        710,
        310,
        250,
        92,
        "Role input (§4)",
        "top 8 library tools,",
        "shown to every role;",
        "3 most similar cases,",
        "recalled each wake",
    ),
    box(
        "comp",
        710,
        410,
        250,
        44,
        "Past-work tool (§4)",
        "reuse a model, as is or refit",
    ),
    edge("flow", [(630, 64), (710, 64)], (670, 58, "ok")),
    edge("flow", [(835, 92), (835, 102)]),
    edge("sealed", [(340, 128), (710, 128)], (525, 122, "fab state, sealed")),
    edge("flow", [(960, 70), (972, 70), (972, 236), (960, 236)]),
    edge("flow", [(340, 200), (710, 200)], (525, 194, "restore · block start")),
    edge("flow", [(340, 281), (710, 281)], (525, 275, "read across blocks")),
    edge("flow", [(340, 331), (710, 331)], (525, 325, "carried")),
    edge("flow", [(340, 381), (710, 381)], (525, 375, "carried")),
    edge(
        "flow",
        [(340, 431), (710, 431)],
        (525, 425, "imported at block start"),
        (525, 447, "own outcomes only, never the truth"),
    ),
    # 5-block continuous evaluation chain
    group(1002, 30, 222, 442, "5-BLOCK CHAIN"),
    *[
        box("data", 1015, 56 + 80 * i, 196, 50, f"block {i + 1}", sub)
        for i, sub in enumerate(
            [
                "days 1–21 · cold start",
                "days 22–42 · carried",
                "days 43–63 · carried",
                "days 64–84 · carried",
                "days 85–105 · traces on",
            ]
        )
    ],
    *[
        edge(
            "flow",
            [(1113, 106 + 80 * i), (1113, 136 + 80 * i)],
            (1119, 125 + 80 * i, "continues", "start"),
        )
        for i in range(4)
    ],
    # Save and resume
    group(24, 492, 1196, 132, "SAVE AND RESUME"),
    box(
        "comp",
        38,
        518,
        206,
        92,
        "Stopped job",
        "saves each arm daily;",
        "a stop request ends it",
        "after the day's save;",
        "stays put while resumed",
    ),
    box("data", 274, 518, 166, 40, "<arm>/saves/<hour>/", "state, line, sizes"),
    box("data", 274, 568, 166, 40, "stopped.json", "no score"),
    box(
        "comp",
        476,
        518,
        234,
        92,
        "Resuming job",
        "continues it on new code;",
        "carries events, rows, stores",
        "& traces/ to saved size",
    ),
    box(
        "data",
        746,
        518,
        214,
        92,
        "score & provenance",
        "whole block, as if left alone;",
        "records where it resumed",
        "and both code versions",
    ),
    box(
        "comp",
        996,
        518,
        210,
        92,
        "Archive & rerun (§9)",
        "stopped job → archive/ after",
        "resume moves; rerun reads",
        "files in runs/ or archive/",
    ),
    edge("flow", [(244, 538), (274, 538)]),
    edge("flow", [(244, 588), (274, 588)]),
    edge("flow", [(440, 538), (476, 538)]),
    edge("flow", [(710, 564), (746, 564)]),
    edge("flow", [(960, 564), (996, 564)], (978, 557, "then")),
]

# §9 Where results go. The VM disk (results root) left, the shared folder right.
FILES_A = [
    ("provenance.json", "settings, code version, seed"),
    ("events.jsonl", "every arm's events"),
    ("rows.jsonl.gz", "every released row"),
    ("score.json", "per fault: wafers, false leads, $"),
    ("explorer_run.json", "the explorer page's file"),
    ("<arm>/traces/", "1 Hz traces + their index"),
    ("stopped.json", "after a stop; no score"),
]
FILES_B = [
    ("<arm>/state.pkl", "what a continued block restores"),
    ("agents/transcript.jsonl", "every agent message"),
    ("agents/library, cases, past", "the carried stores"),
    ("agents/kept/", "every agent code run"),
    ("<arm>/saves/<hour>/", "daily save; dropped on finish"),
]
RESULTS = [
    region("vm", 8, 8, 600, 564, "VM DISK · RESULTS ROOT"),
    region("shared", 628, 8, 604, 564, "SHARED FOLDER · GITCLONE/AI_SEMI/RESULTS"),
    box("comp", 30, 44, 170, 56, "Job runner (§1)", "while the job runs"),
    box("data", 380, 44, 210, 56, "moved_to_shared/", "the VM copy, set aside"),
    group(24, 118, 570, 364, "RUNS/<JOB ID>/ · ONE RUN FOLDER"),
    *[box("data", 40, 142 + 48 * i, 265, 40, n, w) for i, (n, w) in enumerate(FILES_A)],
    *[
        box("data", 315, 142 + 48 * i, 265, 40, n, w)
        for i, (n, w) in enumerate(FILES_B)
    ],
    box("sealed", 315, 382, 265, 40, "<arm>/sealed/", "truth, fab state"),
    edge("flow", [(115, 100), (115, 118)]),
    box("data", 30, 508, 170, 48, "run_logs/", "one log per job"),
    box("data", 220, 508, 170, 48, "llm_cache/", "replies by request hash"),
    box("data", 410, 508, 170, 48, "reruns/", "from the rerun script (§6)"),
    edge("flow", [(30, 72), (16, 72), (16, 532), (30, 532)]),
    edge("flow", [(305, 482), (305, 508)], (311, 498, "LLM calls", "start")),
    edge("flow", [(580, 306), (588, 306), (588, 532), (580, 532)]),
    # The automatic move, and what reads the moved runs
    box(
        "comp",
        648,
        44,
        200,
        102,
        "Auto move",
        "stages a partial copy,",
        "verifies byte for byte,",
        "renames to runs/<id>/,",
        "sets VM copy aside",
    ),
    edge(
        "flow",
        [(594, 140), (630, 140), (630, 104), (648, 104)],
    ),
    edge("flow", [(648, 72), (590, 72)]),
    box(
        "data",
        900,
        44,
        300,
        64,
        "runs/<job id>/",
        "finished runs + run_logs/ + reruns/",
        "byte-verified",
    ),
    edge("flow", [(848, 76), (900, 76)]),
    box(
        "comp",
        900,
        156,
        300,
        72,
        "Explorer build",
        "adds the run to a new page",
        "called automatically after move",
    ),
    edge("flow", [(1050, 108), (1050, 156)]),
    edge(
        "flow",
        [(748, 146), (748, 192), (900, 192)],
        (824, 185, "adds the run"),
    ),
    box(
        "data",
        900,
        272,
        300,
        56,
        "viz/explorer/<stamp>/",
        "page + one file per run",
    ),
    box("data", 900, 372, 300, 50, "published page", "one fixed link"),
    edge("flow", [(1050, 228), (1050, 272)]),
    edge(
        "flow",
        [(1050, 328), (1050, 372)],
        (1056, 354, "a session republishes", "start"),
    ),
    box(
        "data",
        648,
        290,
        200,
        76,
        "archive/<job id>/",
        "broken & resumed-from runs,",
        "listed in the archive's README",
    ),
    edge("flow", [(594, 328), (648, 328)], (621, 321, "broken")),
    edge(
        "flow",
        [(690, 146), (690, 290)],
        (696, 232, "stopped job, once", "start"),
        (696, 243, "its resume moved", "start"),
    ),
]

SECTIONS = [
    {
        "id": "full",
        "no": "§1",
        "title": "Full system",
        "caption": (
            "Three arms watch copies of one seeded fab; no arm reads the sealed "
            "folder. A finished run moves to the shared folder by itself and joins "
            "the explorer."
        ),
        "svg": (
            "full",
            1256,
            912,
            (
                "Full system. The job runner starts three arms on copies of one "
                "seeded fab and saves each arm daily. Each 1 h step the loop passes "
                "released rows to the arm and the ranker, and sends requests to the "
                "engineer. Agents call Gemini through the LLM cache and send learned "
                "torch or scikit-learn fits to the Colab L4, with views and traces "
                "up to the fit cut. At run end the scorer and the explorer export "
                "run; then the run is copied to the shared folder, verified byte for "
                "byte, and added to a new explorer page."
            ),
            FULL,
        ),
        "legend": [
            "vm",
            "colab",
            "google",
            "shared",
            "group",
            "comp",
            "stack",
            "data",
            "sealed",
            "flow",
            "cross",
            "sealedflow",
        ],
    },
    {
        "id": "fab",
        "no": "§2",
        "title": "Fab simulator",
        "caption": (
            "Each arm's fab runs lots through the line and releases each value only "
            "when it becomes known. With traces on, etch also keeps a 1 Hz trace and "
            "40 step summaries for each wafer. Planted faults stay in the sealed "
            "folder."
        ),
        "svg": (
            "fab",
            1230,
            716,
            (
                "Fab simulator. Lots go through deposition, litho, etch, defect "
                "inspection and sort; metrology reads film, CD and depth, and "
                "maintenance cleans and repairs. Datasets drive the machines, "
                "including the course's mean 1 Hz etch profile from 60 wafers and "
                "its noise SDs. Harmless events and planted faults act on tagged "
                "machines; a recalibration offsets one sensor of one etch chamber, "
                "and gauge faults affect depth readings only. With traces on (off by "
                "default, on in block 5), etch keeps each wafer's 100-step trace in "
                "the trace store, shaped by every etch change that moves a sensor "
                "except recalibrations, and releases 40 step summaries at etch's "
                "end."
            ),
            FAB,
        ),
        "legend": [
            "vm",
            "group",
            "comp",
            "data",
            "sealed",
            "flow",
            "sealedflow",
            "tagfault",
            "tagharm",
        ],
    },
    {
        "id": "wm2",
        "no": "§3",
        "title": "The three arms and the ranker (WM2)",
        "caption": (
            "With traces on, the human arm's charts and the fixed script's extra "
            "screen use the 40 trace summaries, clean cycle removed. WM2 learns only "
            "from the 8 core sources, never traces or summaries."
        ),
        "svg": (
            "wm2",
            1240,
            816,
            (
                "The three arms and WM2. Status quo waits for sort. The human arm "
                "takes leads in turn from SPC (with traces on, 40 trace summaries "
                "with each chamber's clean cycle removed, sharing a 5-in-40 alarm "
                "rate, else the 5 sensor means; plus drift-corrected depth), the "
                "fixed script (6 core screens sharing 3 places, a summary screen "
                "with its own 3 places, and 3 depth readings every 8 h) and "
                "commonality on sort. The agent team uses 2-sigma watch charts, "
                "monitors, traces, ML models and WM2. WM2 fits 5 seeded members on "
                "the 8 core sources only and ranks leads by wafers saved."
            ),
            WM2,
        ),
        "legend": ["vm", "group", "comp", "data", "flow"],
    },
    {
        "id": "agents",
        "no": "§4",
        "title": "Agent team",
        "caption": (
            "A sweep each shift, or a watch-chart or monitor trip, wakes search, "
            "test and critic in order. Each reads the views and, with traces on, the "
            "1 Hz traces in the jail; compaction cuts a conversation to 20% of its "
            "window."
        ),
        "svg": (
            "agents",
            1300,
            730,
            (
                "Agent team. A shift sweep or a watch-chart or monitor trip wakes "
                "search, test and critic in order. Each role gets its input, calls "
                "Gemini through the LLM cache, and uses its tools: request readings "
                "reaches the loop, compare the released tables, run Python the jail, "
                "the world model the ranker, past work the stores, set threshold the "
                "threshold rule, and claim and review the checker. The test role is "
                "told to try the course's ML methods: sequence models on traces, "
                "virtual metrology, map CNNs, and autoencoders or PCA. Compaction "
                "shrinks a conversation from 80% to 20% of its window, and a compact "
                "reply stops at 13,107 tokens. Thinking time goes on the fab clock."
            ),
            TEAM,
        ),
        "legend": [
            "vm",
            "google",
            "group",
            "comp",
            "data",
            "flow",
            "cross",
        ],
    },
    {
        "id": "claims",
        "no": "§5",
        "title": "Claims and the checker",
        "caption": (
            "A claim is registered first, then tested once on each new 24 h window. "
            "A model claim fits only on data from before its null, so the null is "
            "out of sample."
        ),
        "svg": (
            "claims",
            1268,
            724,
            (
                "Claims and the checker. The test role, monitors and the human arm's "
                "script make claims on views, traces and trace summaries; the critic "
                "keeps or rejects pending claims. The checker registers each claim, "
                "then tests it on each new 24 h window against the same test on "
                "peers over the 336 h before the claimed start, with values from 504 "
                "h before it. When 200 rows come before that null, a model claim's "
                "fit ends there. E-values multiply, and a claim is accepted at E at "
                "least 1 over alpha. An accepted claim is a lead for 72 h; the "
                "ranker orders leads, the engineer inspects, and the verdict closes "
                "claims and feeds case memory, the tool library, monitors and the "
                "threshold rule."
            ),
            CLAIMS,
        ),
        "legend": ["vm", "group", "comp", "data", "flow"],
    },
    {
        "id": "fit",
        "no": "§6",
        "title": "Model fit path",
        "caption": (
            "Every model fit runs in the VM jail first. Only learned torch or "
            "scikit-learn models go to the Colab L4, with views and traces up to the "
            "fit cut; statistics stay on the VM."
        ),
        "svg": (
            "fit",
            1240,
            580,
            (
                "Model fit path. The test role sends a model claim with fit and "
                "value code. The fit runs in the VM jail first, on data up to the "
                "fit cut, 336 h before the claimed start, when 200 earlier rows "
                "exist. A fit that returns a learned torch or scikit-learn model, or "
                "one that needs a GPU, goes to the Colab L4 with parquet views and "
                "only the new trace rows; the first fit starts the runtime and pins "
                "package versions. A statistic stays on the VM and the agent is "
                "told. The value runs in the jail on each checker window, and every "
                "code run is kept for reruns."
            ),
            FIT,
        ),
        "legend": [
            "vm",
            "colab",
            "comp",
            "data",
            "flow",
            "cross",
        ],
    },
    {
        "id": "memory",
        "no": "§7",
        "title": "Memory across blocks",
        "caption": (
            "Each 21-day block continues the one before it. Each arm's fab and state "
            "carry on, earlier traces stay readable, and a daily save lets a stopped "
            "block resume."
        ),
        "svg": (
            "memory",
            1240,
            648,
            (
                "Memory across blocks. The continuation check verifies every arm "
                "finished and the settings match, allowing traces to turn on, as in "
                "block 5. Block n restores each arm's state, can read earlier "
                "blocks' traces, carries the library and cases, and imports past "
                "work. Each arm saves daily. A stop request ends a job after the "
                "day's save, with no score; a job that continues it on new code "
                "carries its logs, stores and traces to the saved size and scores "
                "the whole block as if it had never stopped. The stopped run goes to "
                "the archive once its resume has moved, and reruns read kept files "
                "from runs or the archive."
            ),
            MEMORY,
        ),
        "legend": [
            "vm",
            "group",
            "comp",
            "data",
            "sealed",
            "flow",
            "sealedflow",
        ],
    },
    {
        "id": "results",
        "no": "§9",
        "title": "Where results go",
        "caption": (
            "A job writes to the VM disk while it runs. When it finishes, it is "
            "copied to the shared folder, verified byte for byte, and added to a new "
            "explorer page."
        ),
        "svg": (
            "results",
            1240,
            580,
            (
                "Where results go. A running job writes its run folder (with traces "
                "and daily saves), its log, the LLM cache and reruns on the VM disk. "
                "When it finishes, the run, its log and reruns are staged as a "
                "partial copy in the shared folder, verified byte for byte and "
                "renamed into runs; the VM copy is set aside. The explorer build "
                "then adds the run to a new page folder, which a session republishes "
                "to one fixed link. Broken runs, and stopped runs whose resume has "
                "moved, go to the archive."
            ),
            RESULTS,
        ),
        "legend": [
            "vm",
            "shared",
            "group",
            "comp",
            "data",
            "sealed",
            "flow",
        ],
    },
]

CSS = """
:root {
  --bg: #f4f6f8; --surface: #ffffff; --ink: #17202b; --ink-2: #4b5768; --line: #7d889a;
  --rule: #d6dce4; --vm: #edf1f5; --vm-line: #b4bfcf; --colab: #fbf0dc;
  --colab-line: #c98a1b; --google: #e6eefc; --google-line: #4d7fe0; --group: #f8fafc;
  --data: #f1f4ec; --data-line: #8f99a8; --sealed: #b42318; --sealed-bg: #fdeceb;
  --cross: #0d7f73;
  --f-display: "Space Grotesk", "Inter", system-ui, sans-serif;
  --f-body: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0e131a; --surface: #161d26; --ink: #e5eaf1; --ink-2: #a3aebd; --line: #8794a7;
  --rule: #283241; --vm: #131b24; --vm-line: #3a475a; --colab: #2a2012;
  --colab-line: #d39b35; --google: #121d33; --google-line: #6c97ee; --group: #18212b;
  --data: #18201a; --data-line: #6b778a; --sealed: #f47067; --sealed-bg: #2c1716;
  --cross: #2bc0ad; color-scheme: dark;
} }
:root[data-theme="dark"] {
  --bg: #0e131a; --surface: #161d26; --ink: #e5eaf1; --ink-2: #a3aebd; --line: #8794a7;
  --rule: #283241; --vm: #131b24; --vm-line: #3a475a; --colab: #2a2012;
  --colab-line: #d39b35; --google: #121d33; --google-line: #6c97ee; --group: #18212b;
  --data: #18201a; --data-line: #6b778a; --sealed: #f47067; --sealed-bg: #2c1716;
  --cross: #2bc0ad; color-scheme: dark;
}
body { background: var(--bg); color: var(--ink); font-family: var(--f-body);
  line-height: 1.5; }
.page { max-width: 1320px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-family: var(--f-display); font-weight: 600; font-size: 1.9rem; margin: 0;
  letter-spacing: -0.01em; text-wrap: balance; }
.meta { color: var(--ink-2); font-size: 0.9rem; margin: 6px 0 0; }
code { font-family: var(--f-mono); font-size: 0.85em; }
nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 4px; }
nav a { color: var(--ink); text-decoration: none; border: 1px solid var(--rule);
  background: var(--surface); border-radius: 999px; padding: 4px 12px;
  font-size: 0.86rem; }
nav a:hover, nav a:focus-visible { border-color: var(--line); outline: none; }
nav a span { color: var(--ink-2); font-family: var(--f-mono); font-size: 0.8rem;
  margin-right: 6px; }
section { margin-top: 34px; display: grid; gap: 10px; scroll-margin-top: 16px; }
h2 { font-family: var(--f-display); font-weight: 600; font-size: 1.3rem; margin: 0;
  display: flex; gap: 10px; align-items: baseline; }
h2 .no { font-family: var(--f-mono); font-size: 0.85rem; color: var(--ink-2);
  font-weight: 500; }
.cap { color: var(--ink-2); margin: 0; max-width: 82ch; }
figure { margin: 0; background: var(--surface); border: 1px solid var(--rule);
  border-radius: 10px;
  min-width: 0; }
.diagram { overflow-x: auto; padding: 12px; }
.diagram svg { display: block; width: 100%; min-width: min(var(--w), 1080px);
  height: auto; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; padding: 10px 14px 12px;
  border-top: 1px solid var(--rule); font-size: 0.8rem; color: var(--ink-2); }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.rg { stroke-width: 1.4; }
.rg.vm { fill: var(--vm); stroke: var(--vm-line); }
.rg.colab { fill: var(--colab); stroke: var(--colab-line); }
.rg.google { fill: var(--google); stroke: var(--google-line); }
.rg.shared { fill: var(--surface); stroke: var(--ink-2); stroke-dasharray: 2 3; }
.rg-t { font: 600 11px var(--f-body); letter-spacing: 0.08em; fill: var(--ink-2); }
.grp { fill: var(--group); stroke: var(--vm-line); stroke-width: 1.2; }
.grp-t { font: 600 9.5px var(--f-body); letter-spacing: 0.07em; fill: var(--ink-2); }
.bx { stroke-width: 1.3; }
.bx.comp { fill: var(--surface); stroke: var(--ink-2); }
.bx.data { fill: var(--data); stroke: var(--data-line); }
.bx.sealed { fill: var(--sealed-bg); stroke: var(--sealed); stroke-width: 1.8; }
.bt { font: 600 12.5px var(--f-body); fill: var(--ink); text-anchor: middle; }
.bt.mono { font: 500 12px var(--f-mono); }
.bs { font: 400 11px var(--f-body); fill: var(--ink-2); text-anchor: middle; }
.tag { font: 600 10px var(--f-body); fill: var(--ink-2); text-anchor: end; }
.tg { font-weight: 500; }
.tg.fault { fill: var(--sealed); }
.tg.harm { fill: var(--ink-2); font-style: italic; }
circle.tg.harm { fill: var(--line); }
.ed { fill: none; stroke-width: 1.6; stroke-linejoin: round; }
.ed.flow { stroke: var(--line); }
.ed.cross { stroke: var(--cross); stroke-width: 2.4; }
.ed.sealed { stroke: var(--sealed); stroke-width: 1.8; }
.ah.flow { fill: var(--line); } .ah.cross { fill: var(--cross); }
.ah.sealed { fill: var(--sealed); }
.el { font: 400 11px var(--f-body); fill: var(--ink-2); paint-order: stroke;
  stroke: var(--vm); stroke-width: 4px; stroke-linejoin: round; }
footer { margin-top: 40px; color: var(--ink-2); font-size: 0.82rem; }
@media (max-width: 520px) { h1 { font-size: 1.5rem; } }
"""

FONTS = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600"
    "&family=Space+Grotesk:wght@500;600&family=JetBrains+Mono:wght@400;500&display=swap"
)


def page() -> str:
    """The whole page: header, a link per section, then each figure."""
    nav = "".join(
        f'<a href="#{s["id"]}"><span>{s["no"]}</span>{E(s["title"])}</a>'
        for s in SECTIONS
    )
    figs = "".join(
        f'<section id="{s["id"]}"><h2><span class="no">{s["no"]}</span>'
        f"{E(s['title'])}</h2>"
        f'<p class="cap">{E(s["caption"])}</p><figure><div class="diagram">'
        f"{svg(*s['svg'])}</div>{legend(s['legend'])}</figure></section>"
        for s in SECTIONS
    )
    return (
        "<title>Fab Agent System Map</title>\n"
        '<meta name="claude:viewport-fit-sides" content="cover">\n'
        '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
        f'<link rel="stylesheet" href="{FONTS}">\n'
        f"<style>{CSS}</style>\n"
        '<div class="page"><header><h1>Fab Agent System Map</h1>'
        '<p class="meta">As built at code <code>1a6408be1b47</code> (block 5), '
        "Nov 27, 2026. Each figure matches the same section of "
        "<code>docs/system_design.md</code>.</p></header>"
        f'<nav aria-label="Diagrams">{nav}</nav>{figs}'
        "<footer>Settings live in <code>configs/</code>.</footer></div>\n"
    )


if __name__ == "__main__":
    OUT.write_text(page())
    print("wrote", OUT)
