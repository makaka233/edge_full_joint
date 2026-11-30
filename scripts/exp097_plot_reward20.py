"""Plot original environment rewards with within-world 20-GS trailing means."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/results/EXP097/figures'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, sharey=True)
    audit = {'window': 20, 'method': 'trailing arithmetic mean; full windows only',
             'boundary': 'reset at every independent world', 'inputs': []}
    for ax, arm, color, title in zip(axes, ['t_only', 'joint'],
                                    ['#2467ad', '#d16a24'], ['T-only', 'Joint D/S/T']):
        for world in range(4):
            path = ROOT / f'runs/results/EXP097/compact/train.{world}.{arm}.json'
            data = json.loads(path.read_text(encoding='utf-8'))
            rows = data['rows']
            y = np.asarray([r['reward_raw'] for r in rows], dtype=float)
            periods = np.asarray([r['period'] for r in rows])
            assert len(y) == 168 and np.isfinite(y).all()
            assert np.array_equal(periods, np.arange(1, 169))
            x = world * 168 + periods
            avg = np.convolve(y, np.ones(20) / 20, mode='valid')
            ax.plot(x, y, color=color, alpha=.23, linewidth=.7,
                    label='Raw reward' if world == 0 else None)
            ax.plot(x[19:], avg, color=color, linewidth=2,
                    label='20-GS trailing mean' if world == 0 else None)
            ax.text((world * 168 + 84.5) / 672, .96, f'World {world + 1}',
                    transform=ax.transAxes, ha='center', va='top', fontsize=10)
            audit['inputs'].append({'path': path.relative_to(ROOT).as_posix(),
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                    'raw_count': len(y), 'mean_count': len(avg)})
        for boundary in [168.5, 336.5, 504.5]:
            ax.axvline(boundary, color='#777777', linestyle='--', linewidth=.8)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_ylabel('Original reward_raw')
        ax.grid(alpha=.18)
        ax.legend(loc='lower left', ncol=2, framealpha=.85)
        ax.set_xlim(1, 672)
    axes[-1].set_xlabel('New training GS (4 independent worlds; 168 GS each)')
    fig.suptitle('EXP097 | Original Reward with 20-GS Moving Average', fontsize=16)
    fig.text(.5, .015, 'Full 20-point windows only; means reset at world boundaries. '
             'Faint lines retain all raw values. Environment Reward, not T utility.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .04, 1, .95])
    for suffix in ['png', 'pdf']:
        fig.savefig(OUT / f'reward_20gs.{suffix}', dpi=180)
    plt.close(fig)
    (OUT / 'reward_20gs_manifest.json').write_text(
        json.dumps(audit, indent=2), encoding='utf-8')
    print(OUT / 'reward_20gs.png')


if __name__ == '__main__':
    main()
