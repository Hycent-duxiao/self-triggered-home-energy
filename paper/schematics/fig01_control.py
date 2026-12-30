"""Fig. 1: one fixed interval for all devices vs. self-triggered decisions, and why the interval is
chosen first. Single column, 238 pt. Panels (a) and (b) use the same rows, time grid and needs; only what differs changes colour.
Blue = commands ("how"), orange = chosen decision interval ("when"), grey = prescribed interval, red = problems."""
import math

from figlib import (qarrow, BLUE, DARK, GREY, INK, LINE, LW_AX, ORANGE, RED, S_LAB, S_MIN, T, arrow, banner, block,
                    check, icon, page, xdot)

W, H = 238, 419
X0, TMAX = 52, 18
DX = (224 - X0) / TMAX
X = lambda t: X0 + DX * t          # noqa: E731
END = X(TMAX) + 10.2
NEED = [{0, 4, 11}, {1, 5}, {10}]          # when each device needs a new command (same in both panels)
FIXED = 3                                  # the fixed interval of (a), in base steps
CHOSEN = [0, 1, 4, 5, 11, 17]              # the decisions of (b)
b = []


def ring(x, y, col=BLUE):
    return (f'<circle cx="{x:.2f}" cy="{y}" r="3.4" fill="#fff" stroke="{col}" stroke-width="1.1"/>'
            f'<circle cx="{x:.2f}" cy="{y}" r="1.45" fill="{col}"/>')


def hold(x, y):
    return f'<circle cx="{x:.2f}" cy="{y}" r="1.7" fill="#fff" stroke="{GREY}" stroke-width="0.7"/>'


def dot(x, y, col):
    return f'<circle cx="{x:.2f}" cy="{y}" r="2.4" fill="{col}"/>'


def need(x, y):
    y -= 1.5                                       # clear of the ring
    return f'<path d="M{x:.2f},{y - 2.6} l2.2,2.6 l-2.2,2.6 l-2.2,-2.6 Z" fill="{BLUE}"/>'


def delay(t0, t1, y):
    return f'<path d="M{X(t0):.2f},{y + 5} v2.2 H{X(t1):.2f} v-2.2" fill="none" stroke="{RED}" stroke-width="0.9"/>'


def hop(x0, x1, y, rise, col, lw=0.9, L=3.9, hw=1.7):
    """Arc of one base step: a half ellipse with a small head that comes down on the next decision."""
    r, yt = (x1 - x0) / 2, y - 3.2
    return (f'<path d="M{x0:.2f},{yt:.2f} C{x0:.2f},{yt - 1.33 * rise:.2f} {x1:.2f},{yt - 1.33 * rise:.2f} {x1:.2f},{yt - L + 0.5:.2f}" '
            f'fill="none" stroke="{col}" stroke-width="{lw}"/>'
            f'<path d="M{x1:.2f},{yt:.2f} l{-hw},{-L} h{2 * hw} Z" fill="{col}"/>')


def arc(t0, t1, y, col):
    if t1 - t0 == 1:
        rise = 8.2
        return hop(X(t0), X(t1), y, rise, col) + T((X(t0) + X(t1)) / 2, y - 5.6 - rise, "1", S_MIN, col, "middle", 700)
    x0, x1 = X(t0) + 2, X(t1) - 2
    rise = min(9.5, 4.2 + 1.3 * (t1 - t0))
    xm = (x0 + x1) / 2
    return (qarrow((x0, y - 2.5), (xm, y - 2.5 - 2 * rise), (x1, y - 2.5), col) +
            T(xm, y - 5 - rise, str(t1 - t0), S_MIN, col, "middle", 700))


def panel(top, title, colour, decisions, when, retains):
    """Rows of (a) and (b): decisions, three devices, base steps."""
    b.append(block(2, top, 234, 131, title, colour))
    yd, rows, axis = top + 37, [top + 58, top + 78, top + 98], top + 111
    b.append(icon("clock", 11, yd, 11, when))
    b.append(T(19, yd + 2.8, "Decide", S_LAB, when, "start", 700))
    b.append(arrow([(X0 - 5, yd), (END, yd)], LINE, LW_AX))
    for t in decisions:
        b.append(f'<line x1="{X(t):.2f}" y1="{yd + 3}" x2="{X(t):.2f}" y2="{rows[-1] - 2}" stroke="{when}" '
                 f'stroke-width="0.5" stroke-dasharray="1 1.4"/>')
        b.append(dot(X(t), yd, when))
    b.extend(arc(t0, t1, yd, when) for t0, t1 in zip(decisions, decisions[1:]))
    for n, y in enumerate(rows):
        b.append(T(6, y + 2.8, f"Device {n + 1}", S_LAB, INK, "start"))
        b.append(arrow([(X0 - 5, y), (END, y)], LINE, LW_AX))
        served = {min(d for d in decisions if d >= t) for t in NEED[n]}      # a need waits for the next decision
        for t in decisions:
            b.append(ring(X(t), y) if t in served else hold(X(t), y) if retains else ring(X(t), y, RED))
        for t in sorted(NEED[n]):
            b.append(need(X(t), y - 7))
            d = min(d for d in decisions if d >= t)
            if d > t:
                b.append(delay(t, d, y))
    b.append(T(6, axis + 1.6, "Base steps", S_MIN, GREY, "start"))
    b.append(f'<path d="M{X(0)},{axis} H{X(TMAX)}" stroke="{GREY}" stroke-width="{LW_AX}"/>' +
             "".join(f'<path d="M{X(t):.2f},{axis} v-2.4" stroke="{GREY}" stroke-width="{LW_AX}"/>' for t in range(TMAX + 1)))
    return top + 115


# ------------------------------------------------------------------ legend
ly = 8
b += [ring(8, ly), T(15, ly + 2.8, "New command", S_LAB),
      hold(126, ly), T(133, ly + 2.8, "Retained (HOLD)", S_LAB),
      ring(8, ly + 13, RED), T(15, ly + 15.8, "Redundant command", S_LAB),
      dot(120, ly + 13, GREY), dot(126, ly + 13, ORANGE), T(133, ly + 15.8, "Decision and interval", S_LAB),
      need(8, ly + 27.5), T(15, ly + 28.8, "New command needed", S_LAB),
      f'<path d="M122,{ly + 24} v2.2 H130 v-2.2" fill="none" stroke="{RED}" stroke-width="0.9"/>', T(133, ly + 28.8, "Delayed command", S_LAB)]

# ------------------------------------------------------------------ (a) and (b)
yb = panel(43, "(a) Fixed interval", DARK, list(range(0, TMAX + 1, FIXED)), GREY, False)
b.append(banner(6, yb, 226, 13, "Redundant and delayed commands", good=False))
yb = panel(179, "(b) Self-triggered decisions (ST-MHSAC)", BLUE, CHOSEN, ORANGE, True)
b.append(banner(6, yb, 226, 13, "Intervals follow the state; HOLD sends nothing", good=True))

# ------------------------------------------------------------------ (c) why the interval comes first
TOP = 315
Y0, DY, TAU = TOP + 38, 5.4, 7.4                  # target temperature, one kelvin, time constant in base steps
SHORT, LONG = 3, 14
Y = lambda th: Y0 - DY * th                        # noqa: E731
b.append(block(2, TOP, 234, 102, "(c) The suitable cooling power depends on the interval", BLUE))


def room(level, start=3.0):
    """First-order response of the room to a constant cooling power."""
    return lambda t: level + (start - level) * math.exp(-t / TAU)


def curve(f, col, lw):
    pts = " ".join(f"{X(t / 10):.2f},{Y(f(t / 10)):.2f}" for t in range(0, 10 * LONG + 21))
    return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{lw}" stroke-linejoin="round"/>'


def tick(x, y, r=3.9):
    return (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{BLUE}"/>'
            f'<path d="M{x - 1.8:.2f},{y:.2f} l1.4,1.5 l2.5,-2.9" fill="none" stroke="#fff" stroke-width="1" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


full, low = room(-6.0), room(-0.3)
b.append(f'<rect x="{X0}" y="{Y(1):.2f}" width="{X(TMAX) - X0:.2f}" height="{2 * DY:.2f}" fill="#fff"/>')
for th, text in ((3, "Too warm"), (0, "Target"), (-4.4, "Too cold")):
    b.append(T(6, Y(th) + 2.6, text, S_LAB, INK, "start"))
yax = Y(-6.4)
b.append(arrow([(X0 - 5, yax), (END, yax)], LINE, LW_AX))
for t in (SHORT, LONG):
    b.append(f'<path d="M{X(t):.2f},{Y(3.2):.2f} V{yax:.2f}" stroke="{ORANGE}" stroke-width="0.8" stroke-dasharray="0.1 2.2" stroke-linecap="round"/>')
b += [curve(full, BLUE, 1.5), curve(low, GREY, 1.1)]
b += [dot(X(t), yax, ORANGE) for t in (0, SHORT, LONG)]
b += [T(X(SHORT), yax + 9.5, "short interval", S_MIN, ORANGE, "middle"), T(X(LONG), yax + 9.5, "long interval", S_MIN, ORANGE, "middle")]
b += [T(X(6.3), Y0 + 25.5, "high power", S_MIN, BLUE, "middle", 700), T(X(8), Y(low(8)) - 5, "low power", S_MIN, GREY, "start", 700)]
b += [tick(X(SHORT), Y(full(SHORT))), xdot(X(SHORT), Y(low(SHORT)), 3.9), xdot(X(LONG), Y(full(LONG)), 3.9), tick(X(LONG), Y(low(LONG)))]
b.append(banner(6, TOP + 87, 226, 13, "Choose the interval first, then the command for it", good=True))

body = "\n".join(b)
page("fig01_control", W, H, body)
print(check("fig01_control", W, H, body) or "self-check passed")
