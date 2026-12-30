"""Figures 4 to 12 of the paper from the stored runs.

    python -m paper.figures [--runs runs] [--out paper/figures] [--only overall effects ...]

* fig04_overall      return without the command cost against the commands per day, every controller
* fig05_effects      return, commands and decisions per day of ST-MHSAC and its variants
* fig06_intervals    (a) chosen intervals by household state, (b) cooling power by interval
* fig07_adjustments  size of the power adjustments, learned retention against a filter
* fig08_day          the second test day under ST-MHSAC, the strongest baseline and the on/off thermostat
* fig09_calendar     commands in every hour of all test days under the same three controllers
* fig10_command_cost ST-MHSAC and the strongest baseline trained with other weights of the command cost
* fig11_homes        score, commands and cost in all five homes
* fig12_curves       validation return during training, ST-MHSAC against each baseline

The day in fig08 is 31 August; a learned controller is shown with the seed that has the median test return among the
seeds 0 to 4. Of each baseline, fig12 shows the configuration, with or without deadband, that has the higher validation
return. LuaLaTeX and the STIX Two fonts are needed; both are part of TeX Live.
Blue stands for ST-MHSAC, orange for decisions and intervals, neutral colours for everything it is compared with.
"""
import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch

from paper import results as tables
from paper.operation import GROUPS, STEPS, commands, decisions, surplus, within
from pipeline.config import ROOT, RUNS

FONTS = str(Path(subprocess.run(['kpsewhich', 'STIXTwoText-Regular.otf'], capture_output=True, text=True).stdout.strip()).parent) + '/'
SINGLE, FULL = 238, 494                # column and text width of the journal, pt
BLUE, BLUE_BG, ORANGE, ORANGE_BG = '#2c5f8a', '#dbe7f2', '#d96d0a', '#fdf0df'
INK, GREY, LINE, GRID = '#1f2937', '#4b5563', '#9aa6b8', '#e4e7ec'
SUN, BAND = '#f3e6c4', '#dde3ec'       # PV surplus, target band
RATED = {'AC': 6.27, 'EWH': 5.5}       # kW
SERVICE_TEMPERATURE = 45               # degrees C
plt.rcParams.update({
    'pgf.texsystem': 'lualatex', 'pgf.rcfonts': False, 'font.family': 'serif', 'font.size': 8, 'axes.labelsize': 8,
    'axes.titlesize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': LINE, 'ytick.color': LINE, 'xtick.labelcolor': GREY, 'ytick.labelcolor': GREY,
    'axes.edgecolor': LINE, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 3, 'axes.spines.top': False,
    'axes.spines.right': False, 'grid.color': GRID, 'grid.linewidth': .5, 'legend.frameon': False,
    'lines.solid_capstyle': 'round', 'axes.axisbelow': True,
    'pgf.preamble': r'\usepackage{fontspec}\usepackage{unicode-math}'
                    rf'\setmainfont{{STIXTwoText}}[Path={FONTS},Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,'
                    r'ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]'
                    rf'\setmathfont{{STIXTwoMath-Regular.otf}}[Path={FONTS}]'})
BETTER = r'$\leftarrow$ better'
THOUSANDS = matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'.replace('-', '−'))


# ---------------------------------------------------------------- layout in points, origin at the top left
def canvas(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def place(fig, x, y, width, height, **options):
    w, h = fig.get_size_inches() * 72
    return fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h], **options)


def write(fig, x, y, text, **options):
    w, h = fig.get_size_inches() * 72
    return fig.text(x / w, 1 - y / h, text, **{'va': 'center', 'fontsize': 7.5, 'color': GREY, **options})


def legend(fig, x, y, handles, gap=1.6, columns=None):
    w, h = fig.get_size_inches() * 72
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(x / w, 1 - y / h), ncol=columns or len(handles), borderpad=0,
               borderaxespad=0, handlelength=1.6, handletextpad=.5, columnspacing=gap)


def hatch(ax, x0, x1, step=2.6):
    """Deadband: 45-degree lines cut to the strip between x0 and x1, as in Figs. 1-3."""
    box = ax.get_position()
    w, h = (box.width, box.height) * ax.figure.get_size_inches() * 72
    left, right = (np.array([x0, x1]) - ax.get_xlim()[0]) / np.diff(ax.get_xlim()) * w
    for c in np.arange(step * .7, h + right - left, step * np.sqrt(2)):
        x = np.array([max(0, c - h), min(right - left, c)])
        ax.plot((left + x) / w, (c - x) / h, color=LINE, lw=.55, transform=ax.transAxes, zorder=0)


def panel(ax, letter, title, pad=5):
    ax.set_title(rf'\textbf{{({letter})}} {title}', loc='left', pad=pad)


# ---------------------------------------------------------------- overall comparison
def extent(fig, text, size=7.5):
    """Width and height of a text in points."""
    label = fig.text(0, 0, text, fontsize=size)
    box = label.get_window_extent(fig.canvas.get_renderer())
    label.remove()
    return box.width * 72 / fig.dpi, box.height * 72 / fig.dpi


def free_places(labels, marks, lines, width, height, reach=7.):
    """Position of the centre of every label inside a panel of ``width`` x ``height``, all in points.

    labels: [(size, own points)], marks: points of all controllers, lines: [(point, point, label that they belong to)].
    A place around the own points of a label costs more, the more it covers, the farther it lies from these points and the
    nearer it lies to the points and lines of others. Labels must not lie on each other; the cheapest arrangement is searched
    from many random ones, changing one label at a time."""
    around = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1), (.6, 1), (-.6, 1), (.6, -1), (-.6, -1)]
    sizes, owner = [np.array(size) for size, _ in labels], np.concatenate([np.full(2 + int(np.hypot(*(b - a)) // 2), k) for a, b, k in lines])
    lines = np.concatenate([np.linspace(a, b, 2 + int(np.hypot(*(b - a)) // 2)) for a, b, _ in lines])

    def cost(k, own, centre):
        def gap(points):                                         # between the box of the label and points
            return np.hypot(*np.maximum(np.abs(points - centre) - sizes[k] / 2, 0).T)
        outside = np.maximum(np.abs(centre - (width / 2, height / 2)) + sizes[k] / 2 - (width / 2, height / 2), 0).sum()
        foreign = [p for p in marks if not (np.abs(own - p).sum(1) < 1e-9).any()]
        near = gap(own).min()
        return (100 * outside + 40 * (gap(marks) < 3.5).sum() + 12 * (gap(lines) < 1.5).sum() + near
                + 3 * max(0, near + 6 - gap(np.array(foreign)).min()) + max(0, near + 4 - gap(lines[owner != k]).min()))

    options = [np.array([point + (dx * (w / 2 + r), dy * (h / 2 + r * .7)) for point in own for r in (reach, 1.7 * reach) for dx, dy in around])
               for (w, h), own in labels]
    alone = [np.array([cost(k, own, centre) for centre in options[k]]) for k, (_, own) in enumerate(labels)]

    def others(k, chosen):                                       # how many other labels every place of label k would cover
        return sum((np.abs(options[k] - options[j][chosen[j]]) < (sizes[k] + sizes[j]) / 2 + 1).all(1) for j in range(len(labels)) if j != k)

    best, random = (np.inf, None), np.random.default_rng(0)
    for _ in range(300):
        chosen = [random.integers(len(places)) for places in options]
        for _ in range(6):
            for k in random.permutation(len(labels)):
                chosen[k] = np.argmin(alone[k] + 200 * others(k, chosen))
        value = sum(alone[k][c] + 100 * others(k, chosen)[c] for k, c in enumerate(chosen))
        if value < best[0] - 1e-9:
            best = value, [places[c] for places, c in zip(options, chosen)]
    return best[1]


def overall(ours, baselines, references, controls=()):
    """ours: measures of the seeds; baselines [(label, without deadband, with deadband or None)]; references [(label, measures)];
    controls [(short label, measures, measures of the baseline that it changes)], joined to this baseline."""
    fig = canvas(SINGLE, 206)
    left, top, width, height = 40, 32, 194, 144
    ax = place(fig, left, top, width, height)
    controllers = [('ST-MHSAC', [ours], BLUE)] + [(label, [g for g in groups if g is not None], GREY) for label, *groups in baselines]
    controllers += [(label, [group], INK) for label, group in references]
    every = [group for _, groups, _ in controllers for group in groups] + [group for _, group, _ in controls]
    ends = lambda key: np.concatenate([group[key].mean() + np.array([-1, 1]) * (tables.half_width(group[key]) if len(group[key]) > 1 else 0)  # noqa: E731
                                       for group in every])
    number, quality = ends('Nc'), ends('no_command')              # the panel holds every interval in full
    span = np.ptp(quality)
    ax.set(xlim=(0, 1.02 * number.max()), ylim=(quality.min() - .04 * span, quality.max() + .08 * span))
    scale = np.array([width / np.diff(ax.get_xlim())[0], height / np.diff(ax.get_ylim())[0]])
    marks, lines, labels = [], [], []                            # what the labels should not cover, in points

    def point(group, style, colour):
        x, y = group['Nc'], group['no_command']
        reach = np.array([tables.half_width(v) if len(v) > 1 else 0 for v in (x, y)])
        ax.errorbar(x.mean(), y.mean(), reach[1], reach[0], ecolor=colour, elinewidth=.6, alpha=.55, zorder=2, lw=0)
        ax.plot(x.mean(), y.mean(), **style)
        marks.append((np.array([x.mean(), y.mean()]) - (ax.get_xlim()[0], ax.get_ylim()[0])) * scale)
        lines.extend((marks[-1] - reach * scale * d, marks[-1] + reach * scale * d, len(labels)) for d in ((1, 0), (0, 1)))

    def join(one, other, style):
        ax.plot([one['Nc'].mean(), other['Nc'].mean()], [one['no_command'].mean(), other['no_command'].mean()], color=LINE, lw=.9, ls=style, zorder=1)

    for label, groups, colour in controllers:
        for index, group in enumerate(groups):
            hollow = len(groups) == 2 and index == 0 or label == 'Every-step SAC'      # which has no deadband either
            style = dict(marker='s' if colour == INK else 'o', ms={BLUE: 5.4, GREY: 4.6, INK: 4.4}[colour], mew=.9, mec=colour,
                         mfc='white' if hollow else colour, lw=0, zorder=4 if colour == BLUE else 3)
            point(group, style, colour)
        if len(groups) == 2:
            join(*groups, '-')
            lines.append((marks[-2], marks[-1], len(labels)))
        labels.append((rf'\textbf{{{label}}}' if colour == BLUE else label, colour, marks[-len(groups):]))
    for label, group, changed in controls:
        point(group, dict(marker='D', ms=3.6, mew=.9, mec=GREY, mfc=GREY, lw=0, zorder=3), GREY)
        join(changed, group, (0, (2, 1.5)))
        lines.append((marks[-1], (np.array([changed['Nc'].mean(), changed['no_command'].mean()]) - (ax.get_xlim()[0], ax.get_ylim()[0])) * scale, len(labels)))
        labels.append((label, GREY, marks[-1:]))
    places = free_places([(extent(fig, label), np.array(own)) for label, _, own in labels], np.array(marks), lines, width, height)
    for (label, colour, _), (x, y) in zip(labels, places):
        ax.text(x / width, y / height, label, transform=ax.transAxes, ha='center', va='center', fontsize=7.5, color=colour, zorder=5)
    ax.set(xlabel='Commands per day', ylabel='Return without command cost')
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid()
    mark = dict(color=GREY, marker='o', ms=4.6, mew=.9, lw=0)
    legend(fig, 8, 14, [Line2D([], [], mfc='white', label='Baseline without deadband', **mark)]      # column by column
           + ([Line2D([], [], color=GREY, marker='D', ms=3.6, lw=0, label='Control, strongest baseline')] if controls else [])
           + [Line2D([], [], label='Baseline with deadband', **mark), Line2D([], [], color=INK, marker='s', ms=4.4, lw=0, label='Without learning')], columns=2)
    return fig


# ---------------------------------------------------------------- learning curves
def curves(ours, baselines, references, interval=.025):
    """ours and baselines [(label, returns [seed, validation])], references {label: return}; ``interval`` in million steps."""
    fig = canvas(FULL, 134)
    shown = np.concatenate([returns.mean(0)[returns.shape[1] // 10:] for returns in (ours, *(b[1] for b in baselines))])
    low = 100 * np.floor((min(shown.min(), *references.values()) - 50) / 100)
    high = 100 * np.ceil((max(shown.max(), *references.values()) + 50) / 100)
    for i, (label, returns) in enumerate(baselines):
        ax = place(fig, 42 + 91.5 * i, 32, 82, 72)
        for y, colour, width in ((returns, LINE, 1.1), (ours, BLUE, 1.3)):
            x, mean = interval * np.arange(1, y.shape[1] + 1), y.mean(0)
            half = np.array([tables.half_width(column) for column in y.T])
            ax.fill_between(x, mean - half, mean + half, color=colour, alpha=.25, lw=0)
            ax.plot(x, mean, color=colour, lw=width)
        for value, style in zip(references.values(), ((0, (4, 2)), (0, (1, 1.5)))):
            ax.axhline(value, color=GREY, lw=.8, ls=style, zorder=1)
        ax.set(xlim=(0, x[-1]), ylim=(low, high))
        ax.set_title(label, loc='left', pad=4)
        ax.grid(axis='y')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        ax.yaxis.set_major_formatter(THOUSANDS)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('Validation return')
    write(fig, 42 + 91.5 * 2 + 41, 127, 'Base steps (million)', ha='center', fontsize=8, color=INK)
    legend(fig, 42, 8, [Line2D([], [], color=BLUE, lw=1.3, label='ST-MHSAC'), Line2D([], [], color=LINE, lw=1.1, label='Baseline named above the panel')]
           + [Line2D([], [], color=GREY, lw=.8, ls=style, label=name) for name, style in zip(references, ((0, (4, 2)), (0, (1, 1.5))))])
    return fig


# ---------------------------------------------------------------- intervals
def effects(rows):
    """rows [(label, measures of the seeds)], ST-MHSAC first; measures None: a heading. Means and 95 % intervals over the seeds.
    Left is better in every panel: the axis of the return, the only measure to be maximized, is reversed."""
    panels = (('return', 'Test return', (-1790, -1300), (-1700, -1400)), ('Nc', 'Commands', (0, 145), (0, 50, 100)),
              ('Nd', 'Decisions', (0, 305), (0, 100, 200)))
    pitch, top, left, width, gap = 11.5, 25, 89, 42, 9
    height = pitch * len(rows)
    fig = canvas(SINGLE, top + height + 26)
    for i, (key, title, limits, ticks) in enumerate(panels):
        ax = place(fig, left + (width + gap) * i, top, width, height)
        for k, (_, found) in enumerate(rows):
            if found is None:
                continue
            colour, x = BLUE if k == 0 else GREY, found[key]
            centre, half = x.mean(), tables.half_width(x)
            assert limits[0] <= centre - half and centre + half <= limits[1], (rows[k][0], key)
            if k == 0:
                ax.axvspan(centre - half, centre + half, color=BLUE, alpha=.14, lw=0, zorder=0)
                ax.axvline(centre, color=BLUE, lw=.8, zorder=1)
            ax.plot([centre - half, centre + half], [k + .5] * 2, color=colour, lw=.9, zorder=2, solid_capstyle='butt')
            ax.plot(centre, k + .5, color=colour, marker='o', ms=4.4 if k == 0 else 3.6, mec='white', mew=.4, zorder=3)
        ax.set(xlim=limits[::-1] if key == 'return' else limits, xticks=ticks, ylim=(len(rows), 0), yticks=[])
        ax.set_xlabel(BETTER, fontsize=7.5, color=GREY)
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
        write(fig, left + (width + gap) * i, 6, title, color=INK)
        write(fig, left + (width + gap) * i, 16, 'per day' if i else '')
    for k, (label, found) in enumerate(rows):
        write(fig, 2 if k == 0 or found is None else 8, top + pitch * (k + .5) + 2.4, rf'\textit{{{label}}}' if found is None else label, va='baseline',
              color=GREY if found is None else INK)
    return fig


def intervals(decided, by_interval):
    """decided and by_interval: one table per seed."""
    fig = canvas(SINGLE, 256)
    top, height, levels = 16, 90, np.arange(5, 61, 5)
    # (a) share of the decisions by state and interval, mean of the seeds
    states = [('Unoccupied', [d['interval'][d['occupancy'] == 0] for d in decided])] + [
        (label, [d['interval'][(d['occupancy'] > 0) & within(d['error'], low, high)] for d in decided]) for label, low, high in GROUPS]
    ax = place(fig, 82, top, 126, height)
    ramp = LinearSegmentedColormap.from_list('orange', ['#ffffff', ORANGE_BG, '#f3b169', ORANGE, '#8a4406'])
    for i, (label, chosen_in) in enumerate(states):
        chosen_in = [x for x in chosen_in if len(x)]              # a seed may never meet a state
        if not chosen_in:
            continue
        share = np.mean([[100 * (x == m).mean() for m in levels] for x in chosen_in], axis=0)
        ax.pcolormesh(np.arange(13), [i, i + 1], share[None], cmap=ramp, vmin=0, vmax=60, edgecolors='white', linewidth=1)
        for j in np.flatnonzero(share >= 9.5):
            ax.text(j + .5, i + .5, f'{share[j]:.0f}', ha='center', va='center', fontsize=7.5, color='white' if share[j] > 34 else INK)
        ax.text(12.4, i + .5, f'{np.mean([x.mean() for x in chosen_in]):.0f} min', va='center', fontsize=7.5, color=GREY)
    ax.set(ylim=(len(states), 0), yticks=np.arange(len(states)) + .5, yticklabels=[label for label, _ in states],
           xlim=(0, 12), xticks=np.arange(1, 12, 2) + .5, xticklabels=levels[1::2], xlabel='Chosen interval (min)')
    ax.tick_params(length=0)
    ax.tick_params(axis='y', labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    write(fig, 2, top - 5, r'\textbf{(a)} Chosen intervals by state (\% of decisions)', fontsize=8, color=INK, va='baseline')
    write(fig, 82 + 12.4 / 12 * 126, top - 5, 'Mean', va='baseline')
    # (b) cooling power in force for a given interval
    top = 153
    height = 76
    ax = place(fig, 82, top, 90, height)
    names, heights = [], []                                       # labels at the right end, from the warmest group down, in points
    for (label, low, high), colour in zip(GROUPS[:1:-1], ('#0f2f49', BLUE, '#7ea6cb')):
        power = [100 * t[found].iloc[:, 2:].mean().to_numpy() for t in by_interval
                 if (found := within(t['temperature_error'], low, high)).any()]
        if not power:                                             # no seed meets this state
            continue
        power = np.mean(power, axis=0)
        assert power.max() < 58                                  # the axis ends at 60
        ax.plot(levels, power, color=colour, lw=1.4)
        names.append(label.split(' too')[0].replace('Over ', '> ').replace(' to ', '–'))
        heights.append(min(power[-1] / 60 * height, heights[-1] - 9.5 if heights else height - 14))      # room for the line above them
    lowest = 5                                                    # and above the axis
    for i in reversed(range(len(names))):
        heights[i] = max(heights[i], lowest)
        lowest = heights[i] + 9.5
        write(fig, 176, top + height - heights[i], names[i] + ' too warm')
    ax.set(xlim=(0, 60), xticks=[15, 30, 45, 60], ylim=(0, 60), xlabel='Given interval (min)', yticks=[0, 20, 40, 60])
    ax.grid(axis='y')
    write(fig, 2, top - 9, r'\textbf{(b)} Cooling power by interval (\% of rated)', fontsize=8, color=INK, va='baseline')
    return fig


# ---------------------------------------------------------------- adjustments
def adjustment_sizes(trace):
    """Change of power (% of the rated power) of every AC and EWH command that keeps the operating mode, the number of
    AC and EWH commands, and the number of days. Same rule as the share of small adjustments (hem/kpi.py)."""
    changes, commands = [], 0
    for _, week in trace.groupby('episode'):
        for device, rated in RATED.items():
            sent = week[week[f'{device}_control'] == 1]          # the first row is the command at the start of the week
            mode, power = sent[f'{device}_state_expectation'].to_numpy(), sent[f'{device}_power_expectation'].to_numpy()
            changes.append(100 * np.abs(np.diff(power))[mode[1:] == mode[:-1]] / rated)
            commands += len(sent) - 1
    return np.concatenate(changes), commands, (len(trace) - trace['episode'].nunique()) / STEPS


def adjustments(ours, filtered):
    """One trace per seed of both policies. The bins are as wide as the deadband."""
    fig = canvas(SINGLE, 124)
    ax = place(fig, 32, 10, 200, 84)
    edges = 3. * np.arange(21)                                   # the last bin holds all larger changes, about one in a hundred
    for label, colour, traces in (('Propose-then-filter', LINE, filtered), ('ST-MHSAC', BLUE, ours)):
        counts = np.mean([np.histogram(np.minimum(sizes, 59), edges)[0] / days for sizes, _, days in map(adjustment_sizes, traces)], axis=0)
        ax.stairs(counts, edges, color=colour, lw=1.4, label=label)
    ax.set(xlim=(0, 60), xticks=range(0, 61, 10), xticklabels=[*range(0, 60, 10), '60+'], xlabel=r'Change of power (\% of rated)', ylabel='Commands per day')
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    ax.set_ylim(0)
    hatch(ax, 0, 3)
    ax.axhspan(.55, .98, .5, 1, transform=ax.transAxes, color='white', lw=0, zorder=.6)      # no grid line behind the legend
    key = place(fig, 138, 34, 12.8, 5.5)
    key.set_axis_off()
    hatch(key, 0, 1)
    write(fig, 155.6, 36.7, 'Deadband', color=INK)
    ax.legend(loc='upper left', bbox_to_anchor=(106 / 200, .97), borderaxespad=0, borderpad=0, handlelength=1.6,
              handletextpad=.6, reverse=True)
    ax.grid(axis='y')
    return fig


# ---------------------------------------------------------------- operation
def one_day(trace, day):
    """Rows of ``day`` (0 = first day of the first week): the state at its start and after each of its base steps."""
    return trace[trace['episode'] == trace['episode'].min()].iloc[day * STEPS:(day + 1) * STEPS + 1].reset_index(drop=True)


def day(columns):
    """columns {controller: rows of one_day}. One column of panels per controller, all with the same axes."""
    strips = ['Peak price', 'WM', 'Decisions']
    fig = canvas(FULL, 217 + 11 * len(strips))
    left, width, step = 62, 137, 145.5
    hours = np.arange(STEPS + 1) / 12
    room_range = [f([rows['indoor_temperature'].pipe(f) for rows in columns.values()]) for f in (np.min, np.max)]
    tank_range = [f([rows['EWH_temperature'].pipe(f) for rows in columns.values()]) for f in (np.min, np.max)]
    for i, (name, rows) in enumerate(columns.items()):
        x, colour = left + step * i, {'ST-MHSAC': BLUE, 'On/off thermostat': '#7a8699'}.get(name, INK)
        room, ac, ewh, tank = (place(fig, x, y, width, h) for y, h in ((30, 38), (82, 30), (126, 30), (162, 26)))
        occupied, target = rows['occupancy'].to_numpy() > 0, rows['target_temperature'].to_numpy()
        edge = np.flatnonzero(np.diff(np.r_[False, occupied, False]))      # start and end of every occupied period
        for start, end in edge.reshape(-1, 2):
            span = slice(start, min(end, STEPS) + 1)
            room.fill_between(hours[span], target[span] - .5, target[span] + .5, color=BAND, lw=0, step='post')
        room.plot(hours, rows['indoor_temperature'], color=colour, lw=1.2)
        room.set_ylim(np.floor(room_range[0] - .3), np.ceil(room_range[1] + .3))
        room.set_title(rf'\textbf{{{name}}}', loc='left', pad=3)
        room.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        tank.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        for ax, device in ((ac, 'AC'), (ewh, 'EWH')):
            ax.fill_between(hours, surplus(rows), color=SUN, lw=0, step='pre')
            ax.fill_between(hours, rows[f'{device}_power'], color=colour, alpha=.25, lw=0, step='pre')
            ax.step(hours, rows[f'{device}_power'], color=colour, lw=.8, where='pre')
            sent = hours[:-1][rows[f'{device}_control'].to_numpy()[1:] == 1]
            ax.vlines(sent, 7.5, 9.1, color=colour, lw=.6, clip_on=False)
            ax.set(ylim=(0, 7), yticks=[0, 3, 6])
        tank.axhline(SERVICE_TEMPERATURE, color=GREY, lw=.8, ls=(0, (4, 2)))
        tank.plot(hours, rows['EWH_temperature'], color=colour, lw=1.2)
        tank.set_ylim(np.floor(min(tank_range[0], SERVICE_TEMPERATURE) - 1), np.ceil(tank_range[1] + 1))
        rows_of = {name: place(fig, x, 194 + 11 * k, width, 8 if name == 'Decisions' else 6) for k, name in enumerate(strips)}
        price = rows['electrical_price'].to_numpy()[:-1]          # a row holds the price of the step after it
        edge = np.flatnonzero(np.diff(np.r_[False, price > price.min(), False]))
        for start, end in edge.reshape(-1, 2):
            rows_of['Peak price'].axvspan(hours[start], hours[end], color=LINE, lw=0)
        running = np.flatnonzero(rows['WM_state'].to_numpy()[1:] > 0)
        rows_of['WM'].bar(hours[running], 1, 1 / 12, align='edge', color=colour, lw=0)
        for at in hours[1:][np.diff(rows['laundry_pending_count']) > 0]:        # the tip points to the time of arrival
            rows_of['WM'].fill([at - .6, at - .6, at - .05], [.05, .95, .5], color=GREY, lw=0, clip_on=False)
        decide = rows_of['Decisions']
        starts = hours[:-1][rows['decision'].to_numpy()[1:] == 1]
        if len(starts) == STEPS:
            decide.axhspan(0, 1, color='#f6c793', lw=0)
            decide.text(12, .46, 'every 5 min', ha='center', va='center', fontsize=7.5, color=INK)
        else:
            decide.vlines(starts, 0, 1, color=ORANGE, lw=.6)
        for ax in (room, ac, ewh, tank, *rows_of.values()):
            last = ax is decide
            ax.set(xlim=(0, 24), xticks=range(0, 25, 6), xticklabels=range(0, 25, 6) if last else [])
            if ax in rows_of.values():
                ax.set(ylim=(0, 1), yticks=[])
                ax.spines['left'].set_visible(False)
                ax.spines['bottom'].set_visible(last)
                ax.tick_params(axis='x', length=2.5 if last else 0)
            else:
                ax.grid(axis='y')
                ax.tick_params(axis='x', length=0)
            if i:
                ax.set_yticklabels([])
        ac.set_yticks([0, 3, 6])
    for y, letter, text, unit in ((49, 'a', 'Room', '°C'), (97, 'b', 'AC', 'kW'), (141, 'c', 'EWH', 'kW'), (175, 'd', 'Tank', '°C')):
        write(fig, 2, y - 4.5, rf'\textbf{{({letter})}} {text}', fontsize=8, color=INK)
        write(fig, 14, y + 5, f'({unit})', fontsize=8, color=INK)
    for y in (76.5, 120.5):
        write(fig, left - 4, y, 'Commands', ha='right')
    for k, name in enumerate(strips):
        write(fig, left - 4, 197 + 11 * k + 1 * (name == 'Decisions'), name, ha='right')
    write(fig, left + step + width / 2, 210 + 11 * len(strips), 'Hour of the day', ha='center', fontsize=8, color=INK)
    handles = [Patch(color=BAND, lw=0, label='Target band while occupied'), Patch(color=SUN, lw=0, label='PV surplus over base demand'),
               Line2D([], [], color=GREY, lw=.8, ls=(0, (4, 2)), label='Service temperature'),
               Line2D([], [], color=GREY, marker='>', ms=4, mew=0, lw=0, label='Laundry task arrives')]
    legend(fig, left, 8, handles)
    return fig


DAYS = 28
COMMANDS = LinearSegmentedColormap.from_list('commands', ['#ffffff', '#c9dbea', '#7fa8cb', BLUE, '#17324b'])


def calendar(controllers, top=12):
    """controllers {name: one trace per seed}. Commands in every hour (down) of every test day (across), mean over seeds."""
    fig = canvas(SINGLE, 220)
    left, width, height, step = 26, 172, 48, 66
    for i, (name, traces) in enumerate(controllers.items()):
        ax = place(fig, left, 16 + step * i, width, height)
        grids = []
        for trace in traces:
            rows = trace.groupby('episode').cumcount() > 0        # without the state at the start of a week
            sent = commands(trace)[rows].to_numpy()
            assert len(sent) == DAYS * STEPS
            grids.append(sent.reshape(DAYS, 24, 12).sum(axis=2))
        grid = np.mean(grids, axis=0)
        image = ax.pcolormesh(np.arange(DAYS + 1), np.arange(25), grid.T, cmap=COMMANDS, vmin=0, vmax=top, lw=0)
        for week in range(1, 4):
            ax.axvline(7 * week, color='white', lw=1.6)
            ax.axvline(7 * week, color=LINE, lw=.5)
        last = i == len(controllers) - 1
        ax.set(xlim=(0, DAYS), ylim=(24, 0), yticks=range(0, 25, 6), xticks=[3.5 + 7 * k for k in range(4)],
               xticklabels=['30 Aug–5 Sep', '6–12 Sep', '13–19 Sep', '20–26 Sep'] if last else [])
        ax.tick_params(axis='x', length=0)
        for side in ax.spines.values():
            side.set_visible(True)
        write(fig, left, 12 + step * i, rf'\textbf{{({"abc"[i]})}} {name}', fontsize=8, color=BLUE if name == 'ST-MHSAC' else INK, va='baseline')
        write(fig, left + width, 12 + step * i, f'{grid.sum(axis=1).mean():.0f} per day', ha='right', fontsize=7.5, color=GREY, va='baseline')
    write(fig, 8, 16 + step + height / 2, 'Hour of the day', rotation=90, ha='center', fontsize=8, color=INK)
    write(fig, left + width / 2, 213, 'Test week', ha='center', fontsize=8, color=INK)
    bar = place(fig, left + width + 9, 16, 6, 2 * step + height)
    fig.colorbar(image, cax=bar, ticks=range(0, top + 1, 3))
    bar.set_yticklabels([*map(str, range(0, top, 3)), f'{top}+'])
    bar.tick_params(length=2)
    write(fig, SINGLE - 4, 16 + step + height / 2, 'Commands per hour', rotation=90, ha='center', fontsize=8, color=INK)
    return fig


# ---------------------------------------------------------------- weight of the command cost
def command_cost(rows, names):
    """rows [(weight, {'ours': measures, 'strongest': measures}, test of the return)]; names {controller: label}. One row per
    weight, one mark per controller, 95 % intervals over the seeds. Left is better in every panel."""
    marks = {'ours': dict(color=BLUE, marker='o', ms=4.8), 'strongest': dict(color=INK, marker='o', ms=4)}
    pitch, top = 21, 26
    height = pitch * len(rows)
    fig = canvas(SINGLE, top + height + 36)
    limits = {}
    for key in ('no_command', 'Nc'):
        ends = np.array([x.mean() + sign * tables.half_width(x) for _, group, _ in rows for x in (group[n][key] for n in marks) for sign in (-1, 1)])
        pad = .06 * np.ptp(ends)
        limits[key] = (ends.max() + pad, ends.min() - pad) if key == 'no_command' else (0, ends.max() + pad)
    ends = np.array([0, *(test[end] for *_, test in rows for end in ('low', 'high'))])
    pad = .06 * np.ptp(ends)
    limits['return'] = (ends.max() + pad, ends.min() - pad)
    panels = (('return', 'Advantage', 'in return'), ('no_command', 'Return', 'without command cost'), ('Nc', 'Commands', 'per day'))
    for i, (key, title, unit) in enumerate(panels):
        ax = place(fig, 33 + 70 * i, top, 61, height)
        for k, (_, group, test) in enumerate(rows):
            if k % 2 == 0:
                ax.axhspan(k, k + 1, color='#f4f6f9', lw=0, zorder=0)
            if key == 'return':
                ax.plot([test['low'], test['high']], [k + .5] * 2, color=BLUE, lw=.8, zorder=2, solid_capstyle='butt')
                ax.plot(test['difference'], k + .5, lw=0, zorder=3, **marks['ours'])
                continue
            for j, (name, style) in enumerate(marks.items()):
                x, y = group[name][key], k + .33 + .34 * j
                ax.plot([x.mean() - tables.half_width(x), x.mean() + tables.half_width(x)], [y, y], color=style['color'], lw=.8, zorder=2,
                        solid_capstyle='butt')
                ax.plot(x.mean(), y, lw=0, zorder=3, **style)
        if key == 'return':
            ax.axvline(0, color='#7a8699', lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.set(xlabel=unit + '\n' + BETTER, xlim=limits[key], ylim=(len(rows), 0), yticks=np.arange(len(rows)) + .5,
               yticklabels=[weight for weight, *_ in rows] if i == 0 else [])
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        if key == 'no_command':
            ax.set_xticks([-1400, -1800])      # wide labels: none at the edge of the panel
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.grid(axis='x')
        ax.tick_params(axis='y', length=0, labelcolor=INK)
        ax.spines['left'].set_visible(False)
        panel(ax, 'abc'[i], title, pad=4)
    write(fig, 6, top - 7, r'$\lambda_{\mathrm{c}}$', color=INK, fontsize=8)
    legend(fig, 33, 7, [Line2D([], [], lw=0, label=names[name], **style) for name, style in marks.items()])
    return fig


# ---------------------------------------------------------------- homes
def homes(rows, names):
    """rows [(name of the home, {controller: measures of the seeds})], controllers 'ours', 'strongest', 'fixed', 'thermostat';
    names {controller: label}. One row per home, one mark per controller, 95 % intervals over the seeds.
    Left is better in every panel: the axis of the score is reversed."""
    marks = {'ours': dict(color=BLUE, marker='o', ms=4.8), 'strongest': dict(color=INK, marker='o', ms=4),
             'fixed': dict(color=GREY, marker='o', ms=4, mfc='white', mew=.9), 'thermostat': dict(color='#7a8699', marker='s', ms=3.8)}
    panels = (('score', 'Score', '', (-32, 100), (0, 40, 80)), ('Nc', 'Commands', 'per day', (0, 165), (0, 50, 100, 150)), ('cost', 'Cost', 'cent/h', (18, 41), (20, 30, 40)))
    pitch, top = 31, 36
    height = pitch * len(rows)
    fig = canvas(SINGLE, top + height + 37)
    for i, (key, title, unit, limits, ticks) in enumerate(panels):
        ax = place(fig, 47 + 65 * i, top, 56, height)
        for k, (_, found) in enumerate(rows):
            if k % 2 == 0:
                ax.axhspan(k, k + 1, color='#f4f6f9', lw=0, zorder=0)
            for j, (name, style) in enumerate(marks.items()):
                if key == 'score' and name == 'thermostat':       # 0 by definition
                    continue
                x, y = found[name][key], k + .2 + .2 * j
                if len(x) > 1:
                    half = tables.half_width(x)
                    ax.plot([x.mean() - half, x.mean() + half], [y, y], color=style['color'], lw=.8, zorder=2, solid_capstyle='butt')
                ax.plot(x.mean(), y, lw=0, zorder=3, **style)
        if key == 'score':
            ax.axvline(0, color='#7a8699', lw=.8, ls=(0, (3, 2)), zorder=1)
        ax.set(xlabel=(unit or r'\phantom{0}') + '\n' + BETTER, xlim=limits[::-1] if key == 'score' else limits, xticks=ticks, ylim=(len(rows), 0), yticks=np.arange(len(rows)) + .5, yticklabels=[name for name, _ in rows] if i == 0 else [])
        ax.grid(axis='x')
        ax.tick_params(axis='y', length=0, labelcolor=INK)
        ax.spines['left'].set_visible(False)
        panel(ax, 'abc'[i], title, pad=4)
    legend(fig, 8, 11, [Line2D([], [], lw=0, label=names[name], **marks[name]) for name in ('ours', 'fixed', 'strongest', 'thermostat')], columns=2)
    return fig


# ---------------------------------------------------------------- from the runs
def test_trace(folder):
    """The test trace of a run, checked against its recorded metrics."""
    trace, kpis = pd.read_csv(folder / 'test_trace.csv.gz'), json.loads((folder / 'test_metrics.json').read_text())['kpis']
    steps = len(trace) - trace['episode'].nunique()
    sizes, sent, _ = adjustment_sizes(trace)
    if not (np.isclose(commands(trace).sum() / steps / 3, kpis['setting_change_rate'])
            and np.isclose((sizes < 10).sum() / sent, kpis['small_update_rate_10pct'])):
        raise ValueError(f'{folder.name}: the trace does not belong to the metrics')
    return trace


def validation_returns(folders):
    """[seed, validation]; the last entry of a record belongs to the final parameters, after the last interval."""
    return np.array([json.loads((folder / 'validation.json').read_text())['returns'][:-1] for folder in folders])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, default=RUNS)
    parser.add_argument('--out', type=Path, default=ROOT / 'paper' / 'figures')
    parser.add_argument('--only', nargs='*', help='names without the number, for example: overall day')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = tables.Results(args.runs)
    found, strongest = results.main_home(), results.strongest
    thermostat = args.runs / f'{tables.HOME}-thermostat'

    def draw_overall():
        pairs = {}                                                # both configurations of a method: without and with deadband
        for key, label, method, delta in tables.BASELINES:
            pairs.setdefault(method, [label, None, None])[1 + (delta is not None)] = found[key]
        return overall(found['ours'], list(pairs.values()), [('On/off thermostat', found['thermostat']), ('MPC', found['mpc'])],
                       [(label, found[f'control/{key}'], found[strongest[0]]) for key, label, _ in tables.CONTROLS])

    def draw_effects():
        rows = [('ST-MHSAC', 'ours'), ('When to act', None), *((f'Fixed {m} min', f'fixed_{m}') for m in (5, 15, 30, 60)),
                ('Random order', 'shuffled'), ('Interval-independent', 'independent'), ('Equal entropy weight', 'equal_entropy'),
                ('Unweighted entropy', 'unweighted'), ('No decision cost', 'no_cost'), ('How to act', None),
                ('No retention', 'no_retention'), ('Propose-then-filter', 'filter')]
        return effects([(label, key and found[key]) for label, key in rows])

    def draw_intervals():
        folders = results.folders(tables.OURS)
        return intervals([decisions(test_trace(folder)) for folder in folders],
                         [pd.read_csv(folder / 'test_each_interval.csv.gz') for folder in folders])

    def draw_adjustments():
        return adjustments(*([test_trace(folder) for folder in results.folders(item)] for item in (tables.OURS, tables.HOW[2])))

    def draw_day():
        def median(item):                                         # the seed with the median test return among the seeds 0 to 4
            seed = int(np.argsort(found[item[0]]['return'][:5])[2])
            return one_day(test_trace(results.folders(item)[seed]), 1)
        return day({'ST-MHSAC': median(tables.OURS), strongest[1]: median(strongest), 'On/off thermostat': one_day(test_trace(thermostat), 1)})

    def draw_calendar():
        return calendar({**{item[1]: [test_trace(folder) for folder in results.folders(item)] for item in (tables.OURS, strongest)},
                         'On/off thermostat': [test_trace(thermostat)]})

    def draw_command_cost():
        rows = [(w, group, tables.compare(group['ours']['return'], group['strongest']['return'])) for w, group in results.other_weights().items()]
        return command_cost(rows, {'ours': 'ST-MHSAC', 'strongest': strongest[1]})

    def draw_homes():
        main_home = {'ours': found['ours'], 'strongest': found[strongest[0]], 'fixed': found[results.best_fixed[0]], 'thermostat': found['thermostat']}
        rows = [('Main home', main_home), *((f'Home {home[-1]}', group) for home, group in results.other_homes().items())]
        return homes(rows, {'ours': 'ST-MHSAC', 'strongest': strongest[1], 'fixed': results.best_fixed[1], 'thermostat': 'On/off thermostat'})

    def draw_curves():
        better = {}
        for item in tables.BASELINES:
            returns = validation_returns(results.folders(item))
            value = returns.max(1).mean()
            if item[2] not in better or value > better[item[2]][2]:
                better[item[2]] = (item[1], returns, value)
        references = {label: json.loads((args.runs / f'{tables.HOME}-{key}/val_metrics.json').read_text())['kpis']['return']
                      for key, label in tables.REFERENCES[:2]}
        return curves(validation_returns(results.folders(tables.OURS)), [(label, returns) for label, returns, _ in better.values()], references)

    drawings = (draw_overall, draw_effects, draw_intervals, draw_adjustments, draw_day, draw_calendar, draw_command_cost, draw_homes, draw_curves)
    for index, draw in enumerate(drawings, 4):
        name = draw.__name__.removeprefix('draw_')
        if not args.only or name in args.only:
            draw().savefig(args.out / f'fig{index:02d}_{name}.pdf', metadata={'CreationDate': None, 'Producer': None, 'Creator': None})
            print(f'fig{index:02d}_{name}.pdf')


if __name__ == '__main__':
    main()
