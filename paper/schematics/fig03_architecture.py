"""Fig. 3: ST-MHSAC control and learning architecture. Full width, 494 pt.
Top: the control loop at a decision (1 inputs, 2 actor, 3 execution, 4 household); in the actor the interval comes first
and the commands are chosen for it.
Bottom: semi-Markov learning from one replay entry per decision (5 replay, 6 critics, 7 actor update).
Blue = commands and learned parts ("how"), orange = decision interval ("when"). Solid bars are the selected ones."""
from figlib import (hatch, qarrow, S_HEAD, BLUE, BLUE_BG, DARK, GREY, INK, LINE, LW_DATA, ORANGE, ORANGE_BG, RX, S_LAB,
                    S_MIN, T, arrow, block, box, check, icon, lines, page, tw, xdot)

W, H = 494, 366
D = dict(col=GREY, lw=0.9, dashed="0.1 2")          # data (dotted, as observations in Fig. 2)
CMD = dict(col=BLUE, lw=1.3)                       # commands
WHEN = dict(col=ORANGE, lw=1.3)                    # decision interval
UPD = dict(col=BLUE, lw=LW_DATA, dashed=True)      # parameter update
TOP, BOT = 16, 180                                 # control-loop row
LT, LB = 204, 340                                  # learning row
YL = (BOT + LT) / 2 + 3                            # labels between the rows
b = []


def nn(x, y, col=BLUE, s=1.0):
    left = [(x - 7 * s, y + d * s) for d in (-6, 0, 6)]
    right = [(x + 7 * s, y + d * s) for d in (-3, 3)]
    return "".join([f'<line x1="{a:.1f}" y1="{c:.1f}" x2="{e:.1f}" y2="{f:.1f}" stroke="{col}" stroke-width="0.5"/>'
                    for a, c in left for e, f in right] +
                   [f'<circle cx="{a:.1f}" cy="{c:.1f}" r="1.8" fill="#fff" stroke="{col}" stroke-width="0.7"/>'
                    for a, c in left + right])


def bar(x, base, w, h, col=BLUE, on=True):
    """One bar centred at x: solid if selected or evaluated, light with an outline otherwise."""
    if on:
        return f'<rect x="{x - w / 2:.2f}" y="{base - h:.2f}" width="{w}" height="{h:.2f}" fill="{col}"/>'
    return (f'<rect x="{x - w / 2 + 0.25:.2f}" y="{base - h + 0.25:.2f}" width="{w - 0.5}" height="{h - 0.25:.2f}" '
            f'fill="{BLUE_BG if col == BLUE else ORANGE_BG}" stroke="{col}" stroke-width="0.5"/>')


def axis(x0, x1, y):
    return f'<path d="M{x0},{y} H{x1}" stroke="{GREY}" stroke-width="0.6"/>'


def dot(x, y, col=GREY, r=1.6):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>'


def card(x, y, w, h, title, col=BLUE, ic=None, left=False):
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{RX}" fill="#fff" stroke="{LINE if col == DARK else col}" stroke-width="0.8"/>'
    tx = x + w / 2
    if left:
        out += icon(ic, x + 10, y + 8.6, 9, col)
        return out + T(x + 17, y + 11.5, title, S_LAB, col, "start", 700)
    if ic:
        tx += 6.5
        out += icon(ic, tx - 1.08 * tw(title, S_LAB) / 2 - 8, y + 8.6, 9, col)
    return out + T(tx, y + 11.5, title, S_LAB, col if col != DARK else INK, "middle", 700)


def lab(x, y, s, col=INK, anchor="middle", size=S_MIN, italic=False):
    return T(x, y, s, size, col, anchor, italic=italic)


# ============================================================ 1 inputs
b.append(block(4, TOP, 90, BOT - TOP, "Inputs", DARK, num=1))
b.append(card(10, TOP + 22, 78, 56, "Observation $x$", DARK))
b += [icon("thermo", 25, TOP + 45, 10, GREY), icon("meter", 41, TOP + 45, 10, GREY),
      icon("person", 57, TOP + 45, 8.5, GREY), icon("clock", 73, TOP + 45, 10, GREY),
      lines(49, TOP + 62, ["temperatures, tasks,", "occupancy, prices"], S_MIN, INK)]
fy = TOP + 93
b.append(card(10, fy, 78, BOT - 4 - fy, "Feasible choices", DARK))
for n in range(5):
    x = 24 + 12.5 * n
    b.append(xdot(x, fy + 21, 3.6) if n == 4 else
             f'<rect x="{x - 4}" y="{fy + 17}" width="8" height="8" rx="1" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="0.7"/>')
b += [lab(49, fy + 35.5, "command labels", GREY),
      f'<rect x="21" y="{fy + 43}" width="22" height="4" fill="{BLUE}"/>',
      hatch(43, fy + 43, 12, 4, step=1.9),
      f'<rect x="55" y="{fy + 43}" width="22" height="4" fill="{BLUE}"/>',
      lab(49, fy + 58, "power ranges", GREY)]
b += [arrow([(49, TOP + 78.4), (49, fy - 0.5)], **D), lab(53, TOP + 88.5, "$\\cal{G}$", INK, "start")]

# ============================================================ 2 actor: the interval first, then the commands for it
AX0, AX1 = 139, 304                                 # common left and right edge of the interval card and the device plate
b.append(block(104, TOP, 204, BOT - TOP, "Actor $\\pi_\\phi$", BLUE, num=2))
b.append(box(108, TOP + 22, 19, 138, "white", lw=0.8))
b += [nn(117.5, TOP + 50, s=0.8),
      f'<g transform="rotate(-90 121 {TOP + 98})">' + T(121, TOP + 98, "Actor encoder", S_LAB, BLUE, "middle", 700) + "</g>"]
# interval head, nu = 6 selected
iy = TOP + 22
b.append(card(AX0, iy, AX1 - AX0, 36.5, "Decision interval $\\nu$", ORANGE, ic="clock", left=True))
PNU = [6, 5, 4, 5, 8, 13, 9, 6, 4, 3, 3, 4]          # probabilities of nu = 1..12
ib = iy + 23.5
b.append(axis(241, 300, ib))
bx = lambda k: 245.2 + 4.6 * k                       # noqa: E731
b += [bar(bx(k), ib, 3.4, h, ORANGE, k == 5) for k, h in enumerate(PNU)]
b += [lab(bx(k), ib + 9, str(k + 1)) for k in (0, 5, 11)]
b.append(lab(AX0 + 4.5, iy + 26.5, "base steps to next decision", GREY, "start"))
# device heads on one plate
py = TOP + 73.5
b.append(f'<rect x="{AX0}" y="{py}" width="{AX1 - AX0}" height="86.5" rx="{RX}" fill="#fff"/>')
b.append(lab(AX1 - 4, py + 83.4, "each device $i$", GREY, "end", italic=True))
b += [arrow([(221.5, iy + 36.9), (221.5, py - 0.5)], **WHEN), lab(226.5, py - 5, "given $\\nu$", ORANGE, "start")]
# choice: HOLD, OFF, two power ranges of one label, one infeasible choice; I_2 selected
cy = py + 6.5
b.append(card(142.5, cy, 85, 70, "Choice $k_i$"))
cb = cy + 42
b.append(axis(149, 225, cb))
for x, h, t in [(156, 15, "HOLD"), (179, 6, "OFF"), (194, 10, "$I_1$"), (207, 22, "$I_2$")]:
    b += [bar(x, cb, 8, h, BLUE, t == "$I_2$"), lab(x, cb + 9, t)]
b.append(xdot(219.5, cb - 4.5, 3.4))
b += [f'<path d="M189,{cb + 12} v2.2 H212 v-2.2" fill="none" stroke="{GREY}" stroke-width="0.7"/>',
      lab(200.5, cb + 22, "COOL")]
# power: I_1 (offered, not chosen), the deadband around the current power (excluded), the density on the chosen I_2
b.append(card(231, cy, 69.5, 70, "Power $q_i\\,\\mid\\,k_i$"))
sb, s0 = cy + 37, 237.5
b += [f'<rect x="{s0 + 2}" y="{sb - 3.5}" width="13" height="3.5" fill="{BLUE_BG}" stroke="{BLUE}" stroke-width="0.5"/>',
      hatch(s0 + 15, sb - 16, 12, 16),
      f'<path d="M{s0 + 27},{sb} V{sb - 8} C{s0 + 33},{sb - 19} {s0 + 43},{sb - 19} {s0 + 50},{sb - 12} '
      f'C{s0 + 53},{sb - 9} {s0 + 55},{sb - 7} {s0 + 57},{sb - 6} V{sb} Z" fill="{BLUE}" stroke="{BLUE}" stroke-width="0.5"/>',
      axis(s0, s0 + 59, sb), f'<path d="M{s0 + 21},{sb} v3" stroke="{INK}" stroke-width="0.8"/>',
      lab(s0 + 8.5, sb + 9, "$I_1$"), lab(s0 + 21, sb + 9.6, "$\\bar{q}_i$"), lab(s0 + 42, sb + 9, "$I_2$"),
      lines(265.7, sb + 20, ["truncated to $I_2$;", "deadband excluded"], S_MIN, GREY)]
# one network: the encoder feeds the interval head and the device heads
b += [arrow([(127.4, iy + 18.2), (AX0 - 0.5, iy + 18.2)], **D), arrow([(127.4, py + 43), (AX0 - 0.5, py + 43)], **D)]
b += [arrow([(88.4, TOP + 50), (107.5, TOP + 50)], **D), arrow([(88.4, fy + 33), (107.5, fy + 33)], **D)]

# ============================================================ 3 execution
b.append(block(318, TOP, 94, BOT - TOP, "Execution", DARK, num=3))
ry = TOP + 22
b.append(card(323, ry, 84, 60, "Retain commands", ORANGE))
yt = ry + 35
b.append(f'<path d="M327,{yt} H401" stroke="{LINE}" stroke-width="0.7"/>')
xs = [331 + 11 * k for k in range(7)]   # nu = 6
for k, x in enumerate(xs):
    b.append(f'<circle cx="{x:.1f}" cy="{yt}" r="2.4" fill="{ORANGE}"/>' if k in (0, 6) else
             f'<circle cx="{x:.1f}" cy="{yt}" r="1.7" fill="#fff" stroke="{GREY}" stroke-width="0.7"/>')
b.append(qarrow((xs[0] + 2, yt - 3.5), ((xs[0] + xs[6]) / 2, yt - 15), (xs[6] - 2, yt - 3.5)))
b.append(lab((xs[0] + xs[6]) / 2, yt - 12.5, "$\\nu=6$", ORANGE))
b.append(lines(365, yt + 11, ["ends early if", "occupancy changes"], S_MIN, GREY))
fx = TOP + 90
b.append(card(323, fx, 84, 70, "Interface $\\cal{F}$", DARK, ic="router"))
pk = lambda x, y, col: icon("packet", x, y, 11, col)          # noqa: E731
b += [box(327, fx + 17, 34, 13, "grey"), lab(344, fx + 26.3, "HOLD"), pk(390, fx + 23.5, LINE),
      f'<path d="M383,{fx + 30} L397,{fx + 17}" stroke="{GREY}" stroke-width="0.9"/>',
      box(327, fx + 36, 34, 13, "blue"), lab(344, fx + 45.3, "new", BLUE),
      arrow([(361.4, fx + 42.5), (384, fx + 42.5)], **CMD), pk(390, fx + 42.5, BLUE),
      lab(365, fx + 62, "$\\lambda_{\\rm{c}}$ per new command", GREY)]

# ============================================================ 4 household
b.append(block(422, TOP, 68, BOT - TOP, "Household", DARK, num=4))
b.append(icon("house", 456, TOP + 46, 28, GREY))
dy = TOP + 75
b.append(f'<rect x="426" y="{dy}" width="60" height="37" rx="{RX}" fill="#fff" stroke="{LINE}" stroke-width="0.8"/>')
for x, name, t in [(436.5, "ac", "AC"), (456, "ewh", "EWH"), (475.5, "wm", "WM")]:
    b += [icon(name, x, dy + 12.5, 14, BLUE), lab(x, dy + 30, t)]
# reward at every base step: one bar per step, the interval ends at the next decision
rb = TOP + 138
b.append(axis(429.5, 483.5, rb))
for k, h in enumerate([7, 5, 9, 6, 8, 4]):
    b.append(f'<rect x="{434 + 8 * k}" y="{rb - h}" width="5" height="{h}" fill="{LINE}"/>')
b += [dot(429.5, rb, ORANGE, 2), dot(483.5, rb, ORANGE, 2)]
b.append(lines(456, rb + 10, ["reward $r$", "every base step"], S_MIN, GREY))

# ============================================================ control-loop arrows
b += [arrow([(AX1 + 0.4, iy + 18.2), (322.5, iy + 18.2)], **WHEN), lab(312, iy + 13.2, "$\\nu$", INK)]
b += [arrow([(AX1, fx + 27), (322.5, fx + 27)], **CMD), lab(312, fx + 21.5, "$a_i$", INK)]
b += [arrow([(407.4, dy + 27), (425.5, dy + 27)], **CMD), lab(417, dy + 22, "$a^{\\rm{exe}}$", INK)]
b += [arrow([(456, TOP), (456, 5), (66, 5), (66, TOP + 21.5)], **D), lab(450, 13.5, "$x'$ at next decision", INK, "end")]

# ============================================================ 5 replay
b.append(block(410, LT, 80, LB - LT, "Replay $\\cal{B}$", DARK, num=5))
b.append(icon("db", 422.5, LT + 33, 12, GREY))
b.append(lines(458, LT + 32, ["one entry", "per decision"], S_MIN, GREY))
yx = LT + 60
b += [dot(422, yx, ORANGE, 2.4), dot(478, yx, ORANGE, 2.4),
      f'<path d="M424.5,{yx} H475.5" stroke="{LINE}" stroke-width="0.7"/>', lab(422, yx - 5, "$x$"), lab(478, yx - 5, "$x'$")]
for k in range(5):
    b.append(f'<path d="M{422 + 56 * (k + 1) / 6:.2f},{yx - 2} v4" stroke="{GREY}" stroke-width="0.7"/>')
# the entry is learned again with any interval up to the chosen one: n = 1, 3, 6 of nu = 6 are drawn
for row, k in enumerate((1, 3, 6)):
    y, end = yx + 7.5 + 5 * row, 422 + 56 * k / 6
    b.append(f'<path d="M422,{y} H{end:.1f} M422,{y - 1.7} v3.4 M{end:.1f},{y - 1.7} v3.4" stroke="{ORANGE}" stroke-width="1.1" fill="none"/>')
b.append(lines(450, yx + 28.5, ["learned with random", "intervals $n\\le\\nu$"], S_MIN, INK))
b += [lab(450, LT + 113, "$R_n=\\sum_m\\gamma^m\\,r_{t+m}-c_{\\rm{d}}$", INK, size=S_LAB),
      lab(450, LT + 127, "$\\Gamma_n=\\gamma^{\\,n}$", INK, size=S_LAB)]
b += [arrow([(450, BOT), (450, LT - 0.5)], **D), lab(446, YL, "$x$, $\\nu$, $a$; $r$, $x'$ per step; $b$", INK, "end")]

# ============================================================ 6 critics
b.append(block(164, LT, 236, LB - LT, "Joint twin critics", BLUE, num=6))
b.append(box(170, LT + 25, 36, 38, "white", lw=0.8))
b.append(lines(188, LT + 41.5, ["critic", "encoder"], S_LAB, BLUE))
b += [nn(240, LT + 32, s=1.15), lab(253, LT + 35, "$Q_1$", INK, "start", S_HEAD),
      nn(240, LT + 57, s=1.15), lab(253, LT + 60, "$Q_2$", INK, "start", S_HEAD)]
jx = 218                                           # encoded input and encoded decision meet ahead of the two output networks
b.append(arrow([(206.4, LT + 44), (jx, LT + 44)], head=False, **D))
b.append(arrow([(jx, LT + 44), (jx, LT + 32), (229.8, LT + 32)], **D))
b.append(arrow([(jx, LT + 44), (jx, LT + 57), (229.8, LT + 57)], **D))
b.append(f'<path d="M268,{LT + 22} H270 V{LT + 67} H268" fill="none" stroke="{GREY}" stroke-width="0.7"/>')
b.append(lab(273.5, LT + 28.5, "$Q_{\\rm{min}}$", INK, "start"))
# target and loss
b.append(card(322, LT + 22, 72, 45, "Target $Y$", BLUE))
b.append(lines(358, LT + 46.5, ["$(\\nu',a')\\sim\\pi_\\phi(\\cdot\\,\\mid\\,x')$", "target critics $\\bar{Q}_j$"], S_MIN, INK))
b.append(arrow([(410, LT + 44), (394.5, LT + 44)], **D))
b += [arrow([(321.6, LT + 44), (270.8, LT + 44)], **UPD), lab(297, LT + 54.5, "$\\sum_j\\,(Q_j-Y)^2$", BLUE)]
# the encoded decision: the command in force of each device, newly sent or retained, and the interval
sx, sy, cw, sh = 212, LT + 74, 33, 15
for n, new in enumerate((False, True, False)):
    x = sx + cw * n
    b.append(f'<rect x="{x}" y="{sy}" width="{cw}" height="{sh}" fill="#fff" stroke="{BLUE}" stroke-width="0.8"/>')
    b.append(icon("packet", x + 9, sy + sh / 2, 9, BLUE if new else LINE))
    if not new:
        b.append(f'<path d="M{x + 3.5},{sy + 12.6} L{x + 14.5},{sy + 2.4}" stroke="{GREY}" stroke-width="0.8"/>')
    b.append(lab(x + 23.5, sy + 10.6, f"$\\bar{{a}}_{n + 1}^+$"))
b.append(f'<rect x="{sx + 3 * cw}" y="{sy}" width="20" height="{sh}" fill="{ORANGE_BG}" stroke="{ORANGE}" stroke-width="0.8"/>' +
         lab(sx + 3 * cw + 10, sy + 10.2, "$n$", ORANGE))
b += [lab(208, sy + 10.4, "$\\psi$", INK, "end", S_HEAD), lab(sx + 1.5 * cw, sy + 24, "commands in force, new or retained", GREY)]
b.append(arrow([(jx, sy), (jx, LT + 57)], head=False, **D))
b.append(arrow([(410, sy + sh / 2), (sx + 3 * cw + 20.5, sy + sh / 2)], **D))
b.append(lab(372, sy + 3.5, "$a$, $n$"))
yq = LT + 105
b += [arrow([(410, yq), (188, yq), (188, LT + 63.5)], **D), lab(372, yq - 4, "$x$")]
b += [dot(jx, c) for c in (LT + 44, LT + 57)]
b += [lab(282, LT + 118, "$Y=R+\\Gamma(1-b)\\,[\\min_j \\bar{Q}_j(x',\\psi')-\\alpha\\,w(\\nu')\\,\\log\\pi_\\phi(a'\\mid x',\\nu')$", INK, size=S_HEAD),
      lab(282, LT + 130, "$-\\,\\alpha_\\nu\\,\\log(|\\cal{V}|\\,p_\\phi(\\nu'\\mid x'))\\,]$", INK, size=S_HEAD)]

# ============================================================ 7 actor update
b.append(block(4, LT, 150, LB - LT, "Actor update (critics fixed)", BLUE, num=7))
ct, chh = LT + 30.5, 99.5
pb = ct + 49
CX, IX = 43.5, 114.5                                # centres of the two cards
b += [card(10, ct, 67, chh, "Commands", BLUE), card(81, ct, 67, chh, "Interval", ORANGE)]
# commands: the interval is drawn uniformly; all choices of device i are summed, the others contribute one sample each
b.append(axis(14, 40, ct + 25))
b += [bar(16 + 2.0 * k, ct + 25, 1.4, 5, ORANGE) for k in range(12)]
b.append(lab(43, ct + 25, "$\\tilde{\\nu}$ uniform", ORANGE, "start"))
b.append(axis(14.5, 36.5, pb))
b += [bar(x, pb, 5, h) for x, h in [(18.5, 16), (25.5, 7), (32.5, 11)]]
for x0, pick in [(50, 2), (64.5, 0)]:
    b.append(axis(x0 - 6, x0 + 6, pb))
    b += [bar(x0 - 3.8 + 3.8 * m, pb, 2.8, h, BLUE, m == pick) for m, h in enumerate([10, 6, 13])]
b += [lab(25.5, pb + 8, "device $i$"), lab(57.3, pb + 8, "others")]
b.append(lines(CX, ct + 71, ["$k_i$ summed, others", "sampled; entropy", "weight $\\alpha\\,w(\\tilde{\\nu})$"], S_MIN, INK))
# interval: probability (bars) and soft value (points) of every interval, each with its own commands
b.append(axis(89, 140, pb))
ux = lambda k: 92.1 + 4.1 * k                        # noqa: E731
VAL = [17, 17.6, 18.6, 20, 22.2, 24, 23.2, 21.6, 20, 18.6, 17.6, 17]
b += [bar(ux(k), pb, 3, h, ORANGE) for k, h in enumerate(PNU)]
b += [dot(round(ux(k), 2), round(pb - v, 2), BLUE, 1.1) for k, v in enumerate(VAL)]
b += [lab(ux(k), pb + 8, str(k + 1)) for k in (0, 5, 11)]
b.append(lab(85, ct + 23, "$\\hat{V}(x,\\nu)$", BLUE, "start"))
b.append(lines(IX, ct + 71, ["own commands for", "each $\\nu$; entropy", "weight $\\alpha_\\nu$"], S_MIN, INK))

# ============================================================ learning arrows
yb = LT + 19
b.append(arrow([(270, LT + 22), (270, yb), (CX, yb), (CX, ct - 0.5)], **D))
b += [arrow([(IX, yb), (IX, ct - 0.5)], **D), dot(IX, yb)]
b += [arrow([(159, BOT), (159, yb)], head=False, **D), dot(159, yb), lab(163, YL, "$\\pi_\\phi(\\cdot\\,\\mid\\,x)$", INK, "start")]
b += [arrow([(117.5, LT), (117.5, TOP + 160.5)], **UPD), lab(113, YL, "gradient", BLUE, "end")]
yr = LB + 9
b.append(arrow([(450, LB), (450, yr), (CX, yr), (CX, ct + chh + 0.5)], **D))
b += [arrow([(IX, yr), (IX, ct + chh + 0.5)], **D), dot(IX, yr)]
b.append(f'<rect x="262" y="{yr - 4}" width="40" height="8" fill="#fff"/>' + lab(282, yr + 2.5, "$x$ from $\\cal{B}$"))

# ============================================================ legend
ly = H - 6
items = [("arr", D, "Data"), ("arr", CMD, "Commands"), ("arr", WHEN, "Interval"),
         ("arr", UPD, "Parameter update"), ("x", None, "Infeasible choice")]
marks = {"arr": 21, "x": 10}
gap = (W - 8 - sum(marks[k] + tw(l) for k, _, l in items)) / (len(items) - 1)
x = 4
for kind, st, l in items:
    b.append(arrow([(x, ly), (x + 18, ly)], **st) if kind == "arr" else xdot(x + 3.5, ly, 3.4))
    x += marks[kind]
    b.append(T(x, ly + 2.8, l, S_LAB))
    x += tw(l) + gap

body = "\n".join(b)
page("fig03_architecture", W, H, body)
print(check("fig03_architecture", W, H, body) or "self-check passed")
