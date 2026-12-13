"""V2 raw paired windows and cold-start placements. No policy or engine calls."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np


SEEDS = (15, 16)
TRAIN = (20271301, 20271302, 20271303, 20271304)
TEST = (20271401, 20271402)
METRICS = ('Raw reward', 'Penalized E2E (ms)')
COLORS = ('#24558e', '#c04a16')
INK = '#193149'


def _read(out):
    with (out/'summary.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    values, maps = {}, {}
    for r in rows:
        s, v, d = (int(r[k]) for k in ('seed', 'version', 'demand'))
        mode, arm = r['mode'], r['arm']
        key = (s, d, v, mode, int(r['draw']) if mode == 'train' else None)
        folder = out/str(d)
        series = list(map(json.loads, (folder/f'{arm}.jsonl').read_bytes().splitlines()))
        n = 1 if mode == 'train' else 4
        if key in values or [(a['gs'], a['arm']) for a in series] != [(i+1, arm) for i in range(n)]:
            raise ValueError(f'Duplicate or incomplete trajectory {key}')
        values[key] = np.array([[a['reward_raw'], a['penalized_ms']] for a in series]).T
        if mode == 'mean':
            plan = json.loads((folder/'plans.json').read_bytes())[arm]
            if plan != [maps.setdefault((s, v), plan[0])] * n:
                raise ValueError('Cold mean deployment changed with the demand or time')
    if len(rows) != 32 or not all(np.isfinite(y).all() for y in values.values()):
        raise ValueError('Expected 16 training and 16 evaluation trajectories')
    return values, maps


def _figure(columns, title, width):
    fig = Figure(figsize=(width, 6.4), layout='constrained')
    axes = fig.subplots(2, columns)
    fig.suptitle(title + '\n', color=INK, weight='bold', fontsize=15)
    for (i, j), ax in np.ndenumerate(axes):
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['bottom', 'left']].set_color('#bdc9d6')
        ax.tick_params(colors=INK, length=0, pad=6)
        ax.grid(axis='y', color='#dfe7ef', linewidth=.8)
        ax.set_axisbelow(True)
        ax.margins(x=.1, y=.12)
        if not j:
            ax.set_ylabel(METRICS[i], color=INK)
    return fig, axes


def _save(fig, ax, dest, columns):
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .959),
               ncol=columns, frameon=False, labelcolor=INK)
    with dest.open('xb') as f:
        fig.savefig(f, format='png', dpi=160)


def _training(out, data):
    fig, axes = _figure(2, 'Training  /  Independent two-hour samples before the update', 11)
    for j, s in enumerate(SEEDS):
        axes[0, j].set_title(f'Seed {s}', color=INK)
        for i, ax in enumerate(axes[:, j]):
            for k in (0, 1):
                y = [data[s, d, 0, 'train', 810000+2*p+k][i, 0] for p, d in enumerate(TRAIN)]
                ax.scatter(np.arange(4)+(.16*k-.08), y, s=48, marker='oD'[k],
                           color=COLORS[k], label=f'Draw {k+1}')
            ax.set_xticks(range(4), TRAIN, fontsize=9)
        axes[1, j].set_xlabel('Demand key', color=INK)
    _save(fig, axes[0, 0], out/'training.png', 2)


def _evaluation(out, data):
    fig, axes = _figure(4, 'Frozen evaluation  /  Four consecutive two-hour windows per path', 14)
    for j, (s, d) in enumerate((s, d) for s in SEEDS for d in TEST):
        axes[0, j].set_title(f'Seed {s}   /   {d}', color=INK, fontsize=11)
        for i, ax in enumerate(axes[:, j]):
            for v, label in enumerate(('Before', 'After')):
                for mode, style in [('mean', 'o-'), ('sample', 's--')]:
                    ax.plot([2, 4, 6, 8], data[s, d, v, mode, None][i], style, color=COLORS[v],
                            label=f'{label}  /  {mode}', ms=5 if v else 9, lw=1.6,
                            mfc=COLORS[v] if v else 'white', mew=1.5)
            ax.set_xticks([2, 4, 6, 8])
        axes[1, j].set_xlabel('Window end (h)', color=INK)
    _save(fig, axes[0, 0], out/'evaluation.png', 4)


def _placement(out, maps):
    fig = Figure(figsize=(13, 6.6), layout='constrained')
    fig.suptitle('Mean deployment  /  One D update\n', color=INK, weight='bold', fontsize=15)
    palette = ['#edf1f5', '#cf531b', '#008578', '#466082']
    for ax, s in zip(fig.subplots(1, 2), SEEDS):
        a, b = [np.unpackbits(np.frombuffer(bytes.fromhex(maps[s, v]), np.uint8)).reshape(28, 32)
                for v in (0, 1)]
        code = a+2*b
        ax.imshow(code, cmap=ListedColormap(palette), vmin=0, vmax=3, interpolation='nearest')
        ax.set_title(f'Seed {s}    /    {a.sum()} to {b.sum()} replicas    /    '
                     f'{(code==2).sum()} added, {(code==1).sum()} removed', color=INK, fontsize=11)
        ax.set(xticks=range(32), yticks=range(28), xlabel='Host index', ylabel='Stage index')
        ax.tick_params(which='both', length=0, labelsize=8, colors=INK)
        ax.set_xticks(np.arange(31)+.5, minor=True)
        ax.set_yticks(np.arange(27)+.5, minor=True)
        ax.grid(which='minor', color='white', lw=.8)
        ax.spines[:].set_visible(False)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(palette, ('Empty', 'Removed', 'Added', 'Retained'))],
               loc='upper center', bbox_to_anchor=(.5, .952), ncol=4, frameon=False)
    with (out/'placement.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=160)


def run(out):
    values, maps = _read(out)
    _training(out, values)
    _evaluation(out, values)
    _placement(out, maps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)
