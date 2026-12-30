"""Fig. 2: household, devices, and the electricity / command / observation flows. Single column, 238 pt.
Blue = commands ("how"), orange = decision interval ("when"), dark = electricity, grey = observations."""
from figlib import (S_HEAD, BLUE, BLUE_BG, DARK, GREY, INK, LINE, LW_CMD, LW_DATA, ORANGE, RX, S_LAB, S_MIN, T, arrow, block,
                    box, check, icon, lines, page, tw)

W, H = 238, 218
E = dict(col=DARK, lw=1.7)          # electricity
C = dict(col=BLUE, lw=LW_CMD)       # commands
O = dict(col=GREY, lw=0.9, dashed="0.1 2")      # observations
OB = 76                             # x of the observation line
BUS = 178                           # y of the electricity bus
b = []


def jdot(x, y, col=GREY):
    return f'<circle cx="{x}" cy="{y}" r="1.6" fill="{col}"/>'


# household
b.append(block(62, 4, 174, 196, "Household", DARK, band=14))
b.append(icon("house", 226, 11, 10, GREY))

# outside: weather and tariff, grid
b.append(f'<rect x="2" y="24" width="52" height="40" rx="{RX}" fill="#fff" stroke="{LINE}" stroke-width="0.8"/>')
b += [icon("sun", 12, 35, 10, GREY), icon("cloud", 26, 35, 11, GREY), icon("tag", 42, 35, 10, GREY),
      lines(28, 50, ["Weather,", "tariff"], S_LAB, INK)]
b += [icon("pylon", 24, BUS - 2, 18, DARK), T(24, BUS + 15, "Grid", S_LAB, INK, "middle")]

# controller: when to decide again and how to act until then (the order belongs to the method, Fig. 3)
b.append(f'<rect x="86" y="24" width="144" height="44" rx="4" fill="#fff" stroke="{BLUE}" stroke-width="0.8"/>')
b.append(T(92, 35.5, "HEMS controller", S_HEAD, BLUE, "start", 700))
b += [box(91, 43, 54, 20, "white_o"), icon("clock", 99.5, 53, 10, ORANGE),
      lines(125, 51, ["When:", "interval $\\nu$"], S_MIN, INK),
      box(160, 43, 65, 20, "white"), icon("packet", 169, 53, 10, BLUE),
      lines(199, 51, ["How:", "commands $a$"], S_MIN, INK)]

# command interface
b.append(box(140, 78, 90, 18, "grey"))
b += [icon("router", 149, 87, 11, BLUE), lines(192, 85, ["Command", "interface $\\cal{F}$"], S_MIN, INK)]
b.append(arrow([(192.5, 63), (192.5, 77.5)], **C))
b.append(arrow([(118, 63), (118, 87), (139.5, 87)], col=ORANGE, lw=LW_CMD))
b.append(T(114, 76, "retain", S_MIN, ORANGE, "end", italic=True))

# devices
b.append(f'<rect x="140" y="116" width="90" height="38" rx="{RX}" fill="#fff" stroke="{BLUE}" stroke-width="0.8"/>')
DX = [(156, "ac", "AC"), (185, "ewh", "EWH"), (214, "wm", "WM")]
for x, name, label in DX:
    b += [icon(name, x, 130, 15, BLUE), T(x, 149, label, S_LAB, INK, "middle")]
b.append(f'<path d="M185,96 V102 M156,102 H214" fill="none" stroke="{BLUE}" stroke-width="{LW_CMD}"/>')
b += [arrow([(x, 102), (x, 115.5)], **C) for x in (156, 185, 214)]
b.append(f'<circle cx="185" cy="102" r="1.6" fill="{BLUE}"/>')

# occupants, PV, base load, meter
b += [icon("person", 100, 86, 12, GREY), T(100, 104, "Occupants", S_LAB, INK, "middle")]
b += [icon("pv", 90, 156, 15, DARK), T(90, 144, "PV", S_LAB, INK, "middle")]
b += [icon("load", 115, 156, 14, DARK), T(115, 144, "Base load", S_LAB, INK, "middle")]
b += [icon("meter", OB, BUS, 13, DARK), T(OB, BUS + 16, "Meter", S_LAB, INK, "middle")]

# electricity
b.append(arrow([(OB + 6.5, BUS), (230, BUS)], head=False, **E))
b.append(arrow([(34, BUS), (OB - 7, BUS)], both=True, **E))
b.append(arrow([(90, 163.5), (90, BUS - 0.9)], **E))
b.append(arrow([(115, BUS), (115, 164)], **E))
for x, _, _ in DX:
    b.append(arrow([(x, BUS), (x, 154.5)], **E))

# observations: one line into the controller
b.append(arrow([(54, 44), (85.5, 44)], **O))
b.append(arrow([(OB, BUS - 7), (OB, 125.8)], **O))          # meter readings join the observation line
b.append(arrow([(OB, 124), (OB, 44)], head=False, **O))
b += [jdot(OB, 44), jdot(OB, 86), jdot(OB, 124)]
b.append(arrow([(93, 86), (OB + 1.8, 86)], **O))
b.append(arrow([(140, 124), (OB + 1.8, 124)], **O))
b.append(T(108, 121.5, "device states", S_MIN, GREY, "middle", italic=True))

# legend
ly = 211
items = [(E, "Electricity"), (C, "Commands"), (dict(col=ORANGE, lw=LW_CMD), "Interval"), (O, "Observations")]
gap = (W - 8 - sum(16 + tw(l) for _, l in items)) / (len(items) - 1)
x = 4
for st, l in items:
    b += [arrow([(x, ly), (x + 13, ly)], **st), T(x + 16, ly + 2.8, l, S_LAB)]
    x += 16 + tw(l) + gap

body = "\n".join(b)
page("fig02_environment", W, H, body)
print(check("fig02_environment", W, H, body) or "self-check passed")
