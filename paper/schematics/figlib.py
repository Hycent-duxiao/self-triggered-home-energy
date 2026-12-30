"""Drawing kit of the schematic figures (Figs. 1 to 3): inline SVG with real text, printed to PDF by Chrome.

Units are points (1 unit = 1 pt), so a font size in this file is the printed size. Each figure script calls
``page(name, width_pt, height_pt, body)``, which writes ``../figures/<name>.pdf``, and ``check``, which verifies the
page size, the fonts, the text sizes and the colours.

Needed: Google Chrome or Chromium (set the environment variable CHROME if it is not found), the STIX Two fonts of
TeX Live, fontTools and poppler (pdfinfo, pdffonts).
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'figures'
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME = (os.environ.get("CHROME") or next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
          or MAC_CHROME)
STIX_DIR = str(Path(subprocess.run(["kpsewhich", "STIXTwoText-Regular.otf"], capture_output=True, text=True).stdout.strip()).parent)
STIX_MATH = f"{STIX_DIR}/STIXTwoMath-Regular.otf"

# ---- colours
BLUE, BLUE_BG, BLUE_L = "#2c5f8a", "#e9f0f7", "#4a7dad"
ORANGE, ORANGE_BG, ORANGE_L = "#d96d0a", "#fdf0df", "#e0811f"   # second theme colour: timing ("when")
RED, RED_BG = "#b03a2e", "#fbecea"
INK, GREY, LINE, DARK, PALE = "#1f2937", "#4b5563", "#9aa6b8", "#2b3340", "#eef0f3"
COLOURS = {BLUE, BLUE_BG, BLUE_L, ORANGE, ORANGE_BG, ORANGE_L, RED, RED_BG, INK, GREY, LINE, DARK, PALE, "#fff", "#ffffff", "none"}

# ---- sizes in pt
S_TITLE, S_HEAD, S_LAB, S_MIN = 9.5, 8.5, 8.0, 7.5
SUB = 0.82            # sub/superscripts (about 6.6 pt)
LW, LW_EM, LW_BOX, RX = 0.8, 1.15, 0.8, 3.2
LW_CMD, LW_DATA, LW_AX, RX_PANEL = 1.0, 0.8, 0.7, 4.0   # commands, data, axes and dimensions; container radius

CSS = f"""
@font-face {{ font-family:"FigSerif"; src:url("file://{STIX_DIR}/STIXTwoText-Regular.otf"); font-weight:400; font-style:normal; }}
@font-face {{ font-family:"FigSerif"; src:url("file://{STIX_DIR}/STIXTwoText-Italic.otf"); font-weight:400; font-style:italic; }}
@font-face {{ font-family:"FigSerif"; src:url("file://{STIX_DIR}/STIXTwoText-Bold.otf"); font-weight:700; font-style:normal; }}
@font-face {{ font-family:"FigSerif"; src:url("file://{STIX_DIR}/STIXTwoText-BoldItalic.otf"); font-weight:700; font-style:italic; }}
@font-face {{ font-family:"FigMath"; src:url("file://{STIX_MATH}"); }}
svg text {{ font-family:"FigSerif",serif; }}
.cal {{ font-family:"FigMath"; font-style:normal; }}
"""

DEFS = f"""
<marker id="ah" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{GREY}"/></marker>
<marker id="ah-ink" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{INK}"/></marker>
<marker id="ah-blue" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{BLUE}"/></marker>
<marker id="ah-red" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{RED}"/></marker>
<marker id="ah-dark" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{DARK}"/></marker>
<marker id="ah-orange" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{ORANGE}"/></marker>
<marker id="ah-line" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="5" refY="2.2" orient="auto"><path d="M0,0.2 L5.2,2.2 L0,4.2 z" fill="{LINE}"/></marker>
<marker id="ah2-dark" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="0.2" refY="2.2" orient="auto"><path d="M5.2,0.2 L0,2.2 L5.2,4.2 z" fill="{DARK}"/></marker>
<marker id="ah2" markerUnits="userSpaceOnUse" markerWidth="5.2" markerHeight="4.4" refX="0.2" refY="2.2" orient="auto"><path d="M5.2,0.2 L0,2.2 L5.2,4.2 z" fill="{GREY}"/></marker>
<linearGradient id="gblue" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{BLUE_BG}"/><stop offset=".55" stop-color="#ffffff"/></linearGradient>
<linearGradient id="gpale" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{PALE}"/><stop offset=".55" stop-color="#ffffff"/></linearGradient>
<linearGradient id="gband" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{BLUE}"/><stop offset="1" stop-color="{BLUE_L}"/></linearGradient>
<linearGradient id="gband-orange" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{ORANGE}"/><stop offset="1" stop-color="{ORANGE_L}"/></linearGradient>
<linearGradient id="gband-dark" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{DARK}"/><stop offset="1" stop-color="{GREY}"/></linearGradient>
<linearGradient id="gorange" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{ORANGE_BG}"/><stop offset=".55" stop-color="#ffffff"/></linearGradient>
<linearGradient id="gred" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{RED_BG}"/><stop offset="1" stop-color="#ffffff"/></linearGradient>
<linearGradient id="gblue-h" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{BLUE_BG}"/><stop offset="1" stop-color="#ffffff"/></linearGradient>
"""

# ---- icons: flat line glyphs in a 16x16 box, stroke = currentColor
ICONS = """
<symbol id="i-ac" viewBox="0 0 16 16"><rect x="1" y="3" width="14" height="6" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.2"/><line x1="3.4" y1="6.9" x2="12.6" y2="6.9" stroke="currentColor" stroke-width="1"/><path d="M4.6,10.8 q-1,1.3 0,2.6 M8,10.8 q-1,1.3 0,2.6 M11.4,10.8 q-1,1.3 0,2.6" fill="none" stroke="currentColor" stroke-width="1"/></symbol>
<symbol id="i-ewh" viewBox="0 0 16 16"><rect x="4.4" y="1.4" width="7.2" height="11.4" rx="3.2" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M6,12.8 v1.8 M10,12.8 v1.8" stroke="currentColor" stroke-width="1.1"/><path d="M8,4.6 q2,2.6 0,4.3 q-2,-1.7 0,-4.3 z" fill="currentColor"/></symbol>
<symbol id="i-wm" viewBox="0 0 16 16"><rect x="2.6" y="1.4" width="10.8" height="13.2" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.2"/><circle cx="8" cy="9.1" r="3.1" fill="none" stroke="currentColor" stroke-width="1.1"/><circle cx="4.9" cy="3.6" r=".7" fill="currentColor"/><circle cx="7" cy="3.6" r=".7" fill="currentColor"/></symbol>
<symbol id="i-person" viewBox="0 0 24 30"><circle cx="12" cy="8" r="5.4" fill="#fff" stroke="currentColor" stroke-width="2"/><path d="M2.5,29 v-3.5 a9.5,9.5 0 0 1 19,0 v3.5" fill="#fff" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></symbol>
<symbol id="i-pv" viewBox="0 0 16 16"><path d="M3,4.5 H13 L14.6,11 H1.4 Z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><path d="M5.6,4.5 L5.1,11 M8,4.5 V11 M10.4,4.5 L10.9,11 M2.2,7.8 H13.8" stroke="currentColor" stroke-width=".8"/><path d="M8,11 V14.4 M5.4,14.4 H10.6" stroke="currentColor" stroke-width="1.1"/></symbol>
<symbol id="i-load" viewBox="0 0 16 16"><rect x="1.6" y="2.4" width="12.8" height="8.6" rx="1" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M5.2,14 H10.8 M8,11 V14" stroke="currentColor" stroke-width="1.1"/></symbol>
<symbol id="i-meter" viewBox="0 0 16 16"><rect x="2.2" y="1.6" width="11.6" height="12.8" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.2"/><rect x="4.4" y="4" width="7.2" height="3.4" fill="none" stroke="currentColor" stroke-width=".9"/><path d="M5.2,10.6 H7.2 M8.8,10.6 H10.8" stroke="currentColor" stroke-width="1.1"/></symbol>
<symbol id="i-pylon" viewBox="0 0 16 16"><path d="M4.4,15 L7.2,1.4 H8.8 L11.6,15 M2.2,4.6 H13.8 M3.4,7.8 H12.6 M5.6,7.8 L10.6,12.6 M10.4,7.8 L5.4,12.6" fill="none" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"/></symbol>
<symbol id="i-sun" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M8,1 V3 M8,13 V15 M1,8 H3 M13,8 H15 M3.1,3.1 L4.5,4.5 M11.5,11.5 L12.9,12.9 M3.1,12.9 L4.5,11.5 M11.5,4.5 L12.9,3.1" stroke="currentColor" stroke-width="1.1" stroke-linecap="round"/></symbol>
<symbol id="i-tag" viewBox="0 0 16 16"><path d="M2,2 H8.4 L14.4,8 L8,14.4 L2,8.4 Z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><circle cx="5.2" cy="5.2" r="1.1" fill="currentColor"/></symbol>
<symbol id="i-house" viewBox="0 0 16 16"><path d="M1.6,8 L8,2 L14.4,8 M3.4,6.6 V14.2 H12.6 V6.6" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><rect x="6.6" y="9.8" width="2.8" height="4.4" fill="none" stroke="currentColor" stroke-width="1"/></symbol>
<symbol id="i-clock" viewBox="0 0 16 16"><circle cx="8" cy="8.6" r="6" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M8,5.2 V8.6 L10.6,10.2 M6.4,1.2 H9.6" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></symbol>
<symbol id="i-router" viewBox="0 0 16 16"><rect x="1.4" y="8.6" width="13.2" height="5.2" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.2"/><circle cx="4.4" cy="11.2" r=".8" fill="currentColor"/><circle cx="6.8" cy="11.2" r=".8" fill="currentColor"/><path d="M11.6,8.6 V5.6 M9,4.4 a3.6,3.6 0 0 1 5.2,0 M7.4,2.8 a5.8,5.8 0 0 1 8.4,0" fill="none" stroke="currentColor" stroke-width="1" stroke-linecap="round"/></symbol>
<symbol id="i-packet" viewBox="0 0 16 16"><rect x="1.4" y="3.4" width="13.2" height="9.2" rx="1" fill="none" stroke="currentColor" stroke-width="1.2"/><path d="M1.8,4 L8,8.8 L14.2,4" fill="none" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round"/></symbol>
<symbol id="i-db" viewBox="0 0 16 16"><ellipse cx="8" cy="3.4" rx="5.6" ry="1.9" fill="none" stroke="currentColor" stroke-width="1.1"/><path d="M2.4,3.4 V12.6 a5.6,1.9 0 0 0 11.2,0 V3.4 M2.4,6.5 a5.6,1.9 0 0 0 11.2,0 M2.4,9.6 a5.6,1.9 0 0 0 11.2,0" fill="none" stroke="currentColor" stroke-width="1.1"/></symbol>
<symbol id="i-cloud" viewBox="0 0 16 16"><path d="M4.4,12.8 a3,3 0 0 1 -0.2,-6 a4,4 0 0 1 7.6,-0.8 a3.4,3.4 0 0 1 0.6,6.8 Z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></symbol>
<symbol id="i-thermo" viewBox="0 0 16 16"><path d="M6.4,9.6 V2.8 a1.6,1.6 0 0 1 3.2,0 V9.6 a3,3 0 1 1 -3.2,0 Z" fill="none" stroke="currentColor" stroke-width="1.1"/><circle cx="8" cy="12" r="1.5" fill="currentColor"/><path d="M8,10.6 V5" stroke="currentColor" stroke-width="1.1"/></symbol>
<symbol id="i-chip" viewBox="0 0 16 16"><rect x="3.4" y="3.4" width="9.2" height="9.2" rx="1" fill="none" stroke="currentColor" stroke-width="1.2"/><rect x="6" y="6" width="4" height="4" fill="currentColor"/><path d="M6,1.2 V3.4 M10,1.2 V3.4 M6,12.6 V14.8 M10,12.6 V14.8 M1.2,6 H3.4 M1.2,10 H3.4 M12.6,6 H14.8 M12.6,10 H14.8" stroke="currentColor" stroke-width="1"/></symbol>
"""

# ---------------------------------------------------------------------------- text
_GREEK_OR_LATIN = re.compile(r"[A-Za-zͰ-Ͽ]")
_CAL = {"G": "\U0001D4A2", "F": "\U0001D4D5", "V": "\U0001D4B1", "B": "ℬ", "D": "\U0001D49F",
        "J": "\U0001D4A5", "K": "\U0001D4A6"}


MACROS = {"\\Delta": "\u0394", "\\Gamma": "\u0393", "\\nu": "\u03bd", "\\gamma": "\u03b3", "\\phi": "\u03c6",
          "\\pi": "\u03c0", "\\mu": "\u03bc", "\\sigma": "\u03c3", "\\theta": "\u03b8", "\\alpha": "\u03b1", "\\lambda": "\u03bb",
          "\\delta": "\u03b4", "\\psi": "\u03c8", "\\sim": "\u223c", "\\mid": "|", "\\in": "\u2208",
          "\\sum": "\u2211", "\\prod": "\u220f", "\\le": "\u2264", "\\ge": "\u2265", "\\times": "\u00d7", "\\cdot": "\u00b7",
          "\\to": "\u2192", "\\minus": "\u2212", "\\prime": "\u2032", "\\pm": "\u00b1", "\\epsilon": "\u03b5", "\\dots": "\u2026", "\\log": "\\rm{log}\u2009", "\\min": "\\rm{min}", "\\,": "\u2009", "\\;": " ", "\\!": ""}
_UPRIGHT = set("\u0394\u0393")      # capital Greek is upright, as in TeX


def _math_runs(s: str, level: tuple = (0.0, 1.0)):
    """Split math text into (text, italic, level, cls) runs; level = (baseline shift in em, scale). ``_x``/``_{..}`` subscript,
    ``^x``/``^{..}`` superscript, ``\\rm{..}`` upright, ``\\cal{X}`` script letter."""
    s = re.sub(r"(\\[A-Za-z]+) +", r"\1", s)      # as in TeX, a space after a command name is dropped
    for k in sorted(MACROS, key=len, reverse=True):
        s = s.replace(k, MACROS[k])
    s = s.replace("'", "\u2032").replace("-", "\u2212")
    if level == (0.0, 1.0):
        for op in ("=", "+", "\u2212", "\u223c", "\u2208", "\u2264", "\u2265"):
            s = re.sub(rf"(?<![\^_{{]){re.escape(op)}", f"\u2009{op}\u2009", s)      # not in a sign such as a^+
        s = s.replace("(\u2009\u2212\u2009", "(\u2212").replace("[\u2009\u2212\u2009", "[\u2212")
        if s.startswith("\u2009\u2212\u2009"):
            s = "\u2212\u2009" + s[3:]
    runs, i = [], 0
    while i < len(s):
        c = s[i]
        if c in "_^":
            j = i + 1
            if s[j] == "{":
                depth, k = 1, j + 1
                while depth:
                    depth += {"{": 1, "}": -1}.get(s[k], 0)
                    k += 1
                inner, i = s[j + 1:k - 1], k
            else:
                inner, i = s[j], j + 1
            sh, sc = level                      # nested scripts shift further but keep the script size
            runs += _math_runs(inner, (sh + (0.28 if c == "_" else -0.36) * sc, SUB))
            continue
        acc = next((a for a in ("\\hat{", "\\tilde{", "\\bar{") if s.startswith(a, i)), None)
        if acc:                         # accent as a combining mark on the last glyph of the argument
            k = s.index("}", i)
            inner = _math_runs(s[i + len(acc):k], level)
            t, it, lv, cl = inner[-1]
            inner[-1] = (t + {"\\hat{": "\u0302", "\\tilde{": "\u0303", "\\bar{": "\u0304"}[acc], it, lv, cl)
            runs += inner
            i = k + 1
            continue
        if s.startswith("\\rm{", i) or s.startswith("\\cal{", i):
            k = s.index("}", i)
            body = s[s.index("{", i) + 1:k]
            if s.startswith("\\cal", i):
                runs.append(("".join(_CAL[ch] for ch in body), False, level, "cal"))
            else:
                runs.append((body, False, level, ""))
            i = k + 1
            continue
        if c == "\u2009":               # thin space, drawn as a reduced space
            runs.append((" ", False, level, "thin"))
        elif c in "\u223c\u2208\u2211\u220f\u2264\u2265":    # relations and the sum sign from the math font
            runs.append((c, False, level, "cal"))
        elif "\u03b1" <= c <= "\u03c9":      # lower-case Greek: STIX math italic, as in the paper
            cp = {"\u03c6": 0x1D719, "\u03b5": 0x1D716}.get(c, 0x1D6FC + ord(c) - 0x3B1)
            runs.append((chr(cp), False, level, "cal"))
        else:
            runs.append((c, bool(_GREEK_OR_LATIN.match(c)) and c not in _UPRIGHT, level, ""))
        i += 1
    return runs


def _runs(s: str):
    """Text with ``$..$`` math segments into runs (text, italic, level, cls)."""
    out = []
    for n, part in enumerate(s.split("$")):
        if n % 2:
            out += _math_runs(part)
        elif part:
            out.append((part, False, (0.0, 1.0), ""))
    return out


def T(x, y, s, size=S_LAB, col=INK, anchor="start", weight=400, italic=False):
    """One line of text; ``$..$`` marks math (italic variables, sub/superscripts)."""
    runs = _runs(s)
    # merge neighbours with equal style
    merged = []
    for r in runs:
        if merged and merged[-1][1:] == r[1:]:
            merged[-1] = (merged[-1][0] + r[0],) + r[1:]
        else:
            merged.append(r)
    spans, shift = [], 0.0
    for text, it, level, cls in merged:
        fs = size * level[1]
        if cls == "thin":
            fs, cls = fs * 0.55, ""
        target = level[0] * size
        dy = target - shift
        shift = target
        style = []
        if it or italic:
            style.append("font-style:italic")
        attrs = f' font-size="{fs:.2f}"' + (f' dy="{dy:.2f}"' if dy else "")
        attrs += f' class="{cls}"' if cls else ""
        attrs += ' xml:space="preserve"' if text.strip() == "" else ""
        attrs += f' style="{";".join(style)}"' if style else ""
        spans.append(f"<tspan{attrs}>{escape(text)}</tspan>")
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-weight="{weight}" '
            f'fill="{col}" font-size="{size}">{"".join(spans)}</text>')


def lines(x, y, rows, size=S_LAB, col=INK, anchor="middle", weight=400, lead=1.22):
    """Several lines of text, first baseline at y."""
    return "".join(T(x, y + n * size * lead, r, size, col, anchor, weight) for n, r in enumerate(rows))


# ---------------------------------------------------------------------------- shapes
def box(x, y, w, h, kind="blue", rx=RX, dashed=False, lw=LW_BOX):
    stroke, fill = {"blue": (BLUE, "url(#gblue)"), "pale": (LINE, "url(#gpale)"), "orange": (ORANGE, "url(#gorange)"),
                    "white": (BLUE, "#fff"), "white_o": (ORANGE, "#fff"), "grey": (LINE, "#fff"), "dark": (DARK, "#fff"),
                    "group": (LINE, PALE), "red": (RED, RED_BG)}[kind]
    dash = ' stroke-dasharray="3 2"' if dashed else ""
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{lw}"{dash}/>')


def _head(tip, prev, col, lw):
    """Filled arrowhead with its tip at `tip`; returns (polygon, point where the line must stop)."""
    L, hw = (5.2, 2.1) if lw < 1.2 else (6.8, 2.8)
    dx, dy = tip[0] - prev[0], tip[1] - prev[1]
    n = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / n, dy / n
    bx, by = tip[0] - L * ux, tip[1] - L * uy
    poly = (f'<path d="M{tip[0]:.2f},{tip[1]:.2f} L{bx - hw * uy:.2f},{by + hw * ux:.2f} '
            f'L{bx + hw * uy:.2f},{by - hw * ux:.2f} Z" fill="{col}"/>')
    cut = min(L - 0.5, n)                       # line stops just inside the base of the head
    return poly, (tip[0] - cut * ux, tip[1] - cut * uy)


def arrow(points, col=GREY, lw=LW, head=True, dashed=False, both=False):
    """Polyline; arrowheads are drawn as shapes and the line stops at their base, not at the tip."""
    pts = [tuple(p) for p in points]
    heads = []
    if head:
        h, pts[-1] = _head(pts[-1], pts[-2], col, lw)
        heads.append(h)
    if both:
        h, pts[0] = _head(pts[0], pts[1], col, lw)
        heads.append(h)
    d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    dash = (f' stroke-dasharray="{dashed}" stroke-linecap="round"' if isinstance(dashed, str)
            else ' stroke-dasharray="3 2"' if dashed else "")
    return (f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{lw}" '
            f'stroke-linejoin="round"{dash}/>' + "".join(heads))


def qarrow(p0, c, p1, col=ORANGE, lw=0.9):
    """Quadratic-curve arrow; the curve is cut at the base of the head."""
    L = 5.2 if lw < 1.2 else 6.8
    pt = lambda t: ((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t * t * p1[0],          # noqa: E731
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t * t * p1[1])
    t = 1.0
    while t > 0 and ((pt(t)[0] - p1[0]) ** 2 + (pt(t)[1] - p1[1]) ** 2) ** 0.5 < L - 0.5:
        t -= 0.002
    # sub-curve [0, t] by de Casteljau
    c2 = ((1 - t) * p0[0] + t * c[0], (1 - t) * p0[1] + t * c[1])
    e = pt(t)
    poly, _ = _head(p1, e, col, lw)
    return (f'<path d="M{p0[0]:.2f},{p0[1]:.2f} Q{c2[0]:.2f},{c2[1]:.2f} {e[0]:.2f},{e[1]:.2f}" fill="none" '
            f'stroke="{col}" stroke-width="{lw}"/>' + poly)


def icon(name, x, y, size, col):
    return (f'<use href="#i-{name}" x="{x - size / 2:.2f}" y="{y - size / 2:.2f}" '
            f'width="{size}" height="{size}" style="color:{col}"/>')


def hatch(x, y, w, h, step=2.6, col=GREY, lw=0.55):
    """Excluded range: 45-degree lines cut to the rectangle. Drawn as lines, since Chrome prints an SVG pattern as a bitmap."""
    d, c, inc = [], x + y + step * 0.7, step * math.sqrt(2)
    while c < x + w + y + h:
        x0, x1 = max(x, c - y - h), min(x + w, c - y)
        d.append(f"M{x0:.2f},{c - x0:.2f} L{x1:.2f},{c - x1:.2f}")
        c += inc
    return f'<path d="{" ".join(d)}" stroke="{col}" stroke-width="{lw}" fill="none"/>'


def xmark(x, y, r=2.6, col=RED, lw=1.1):
    return (f'<path d="M{x - r},{y - r} L{x + r},{y + r} M{x - r},{y + r} L{x + r},{y - r}" '
            f'stroke="{col}" stroke-width="{lw}" stroke-linecap="round"/>')


def xdot(x, y, r=4.2):
    """The mark for 'problem / not allowed': red disc with a white cross."""
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{RED}"/>' + xmark(x, y, r * 0.45, "#fff", 1.0)


# ---------------------------------------------------------------------------- export
def page(name: str, width: float, height: float, body: str) -> Path:
    """Write ``name.html`` and print it to ``../figures/name.pdf`` (size in pt)."""
    html = Path(tempfile.gettempdir()) / f"{name}.html"
    w_mm, h_mm = width * 25.4 / 72, height * 25.4 / 72
    html.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>{name}</title>
<style>
@page {{ size: {w_mm:.3f}mm {h_mm:.3f}mm; margin: 0; }}
* {{ margin:0; padding:0; }}
html,body {{ width:{w_mm:.3f}mm; height:{h_mm:.3f}mm; background:#fff; overflow:hidden; }}
svg {{ display:block; }}
{CSS}
</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{w_mm:.3f}mm" height="{h_mm:.3f}mm">
<defs>{DEFS}{ICONS}</defs>
{body}
</svg></body></html>
""", encoding="utf-8")
    pdf = OUT / f"{name}.pdf"
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True)
    return pdf


def check(name: str, width: float, height: float, body: str) -> list[str]:
    """Check of a figure: page size, one page, fonts embedded, sizes, colours."""
    problems = []
    info = subprocess.run(["pdfinfo", str(OUT / f"{name}.pdf")], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info).groups())
    if pages != 1:
        problems.append(f"{pages} pages")
    if abs(w - width) > 1.5 or abs(h - height) > 1.5:
        problems.append(f"page {w:.1f} x {h:.1f} pt, expected {width} x {height}")
    fonts = subprocess.run(["pdffonts", str(OUT / f"{name}.pdf")], capture_output=True, text=True).stdout
    for row in fonts.splitlines()[2:]:
        cols = row.split()
        if not any(k in cols[0] for k in ("STIXTwoText", "STIXTwoMath")):
            problems.append(f"font {cols[0]}")
        if "no" in cols[-5:-3]:
            problems.append(f"font not embedded {cols[0]}")
    for fs in re.findall(r'<text [^>]*font-size="([\d.]+)"', body):
        if float(fs) < S_MIN - 1e-6:
            problems.append(f"font size {fs}")
    if re.search(r'(?:fill|stroke)-opacity', body):
        problems.append("opacity tint (use a palette colour)")
    for colour in set(re.findall(r'(?:fill|stroke|stop-color|color)[=:]"?(#[0-9a-fA-F]{3,6})', body)):
        if colour.lower() not in {c.lower() for c in COLOURS}:
            problems.append(f"colour {colour}")
    return problems


# ---------------------------------------------------------------------------- text width
_ADV = None


def tw(s: str, size: float = S_LAB) -> float:
    """Approximate printed width (pt) of a label, from the STIX Two Text advance widths."""
    global _ADV
    if _ADV is None:
        from fontTools.ttLib import TTFont
        f = TTFont(f"{STIX_DIR}/STIXTwoText-Regular.otf")
        cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
        _ADV = {chr(c): hmtx[g][0] / upm for c, g in cmap.items()}
    total = 0.0
    for text, _, level, _ in _runs(s):
        total += sum(_ADV.get(c, 0.55) for c in text) * size * level[1]
    return total


# ---------------------------------------------------------------------------- soft panels
SOFT = {BLUE: BLUE_BG, ORANGE: ORANGE_BG, DARK: PALE}


def block(x, y, w, h, title, col=BLUE, band=15, num=None, lw=None, size=S_HEAD, note=None):
    """Soft panel: light tint of the theme colour, no outline; numbered badge and coloured title."""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{RX_PANEL}" fill="{SOFT[col]}"/>']
    tx, ty = x + 6, y + 11.5
    if num is not None:
        out.append(f'<circle cx="{x + 10.5}" cy="{ty - 3}" r="5" fill="{col}"/>' +
                   T(x + 10.5, ty - 0.2, str(num), S_MIN, "#fff", "middle", 700))
        tx = x + 19
    out.append(T(tx, ty, title, size, col, "start", 700))
    if note:
        out.append(T(x + w - 5, ty, note, S_MIN, GREY, "end", italic=True))
    return "".join(out)


def banner(x, y, w, h, text, good=True, col=BLUE):
    """Conclusion line: tick in the theme colour, or the red problem mark, then the text (no box)."""
    cy = y + h / 2
    if good:
        mark = (f'<circle cx="{x + 8}" cy="{cy}" r="4.2" fill="{col}"/>'
                f'<path d="M{x + 6},{cy} l1.5,1.6 l2.8,-3.2" fill="none" stroke="#fff" stroke-width="1.1" '
                f'stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        mark = xdot(x + 8, cy, 4.2)
    return mark + T(x + 15.5, cy + 2.9, text, S_LAB, INK if good else RED, "start", 700)


def subhead(x, y, text, col=BLUE):
    """Sub-heading with a short colour bar."""
    return (f'<rect x="{x}" y="{y - 7}" width="2" height="8.6" rx="1" fill="{col}"/>' +
            T(x + 5, y, text, S_LAB, INK, "start", 700))


def capsule(x, y, w, h, text, col=GREY, dashed=True, size=S_MIN, fill="#fff"):
    dash = ' stroke-dasharray="2.4 1.6"' if dashed else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}" stroke="{col}" stroke-width="0.9"{dash}/>'
            + T(x + w / 2, y + h / 2 + 2.7, text, size, INK, "middle"))
