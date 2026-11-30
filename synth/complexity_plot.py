"""Atom-count errors and UMA relaxation RMSD as a function of molecular complexity.

    python -m synth.complexity_plot                       # every method, Ro4
    python -m synth.complexity_plot --method rdkit        # just one
    SYNTH_DATASET=1k_smiles_ro5 python -m synth.complexity_plot

Three panels, one per descriptor of the target SMILES: heavy-atom count, ring count and
Bertz complexity. In each bin of the descriptor:
  bars   (left axis)  fraction of molecules generated with the wrong atom count
  points (right axis) mean RMSD between the generated and the UMA-relaxed geometry, with
                      its standard error, over the molecules UMA relaxed (right atoms only)

Reads cache/<dataset>/uma_<method>.pkl (python -m synth.uma_stage) and writes
figures/<dataset>_uma/complexity_<method>.{png,csv}, plus complexity_combined.png: RMSD
of every method on top, wrong-atom fraction of the LLM methods below.
"""
import argparse
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import GraphDescriptors, rdMolDescriptors  # noqa: E402

from . import chem, config  # noqa: E402
from .plots import best_rmsd  # noqa: E402

# (column, axis label, bin edges). Bins are [lo, hi); the first and last are open-ended so
# the sparse tails do not get bins of their own. Ro5 molecules are larger than Ro4 ones, so
# each dataset has its own edges.
if config.DATASET == '1k_smiles_ro5':
    DESCRIPTORS = [
        ('heavy_atoms', 'Heavy atoms', [20, 24, 26, 28, 30, 32, 34]),
        ('rings', 'Rings', [2, 3, 4, 5, 6]),
        ('bertz', 'Bertz complexity', [600, 800, 900, 1000, 1100, 1200, 1300]),
    ]
else:
    DESCRIPTORS = [
        ('heavy_atoms', 'Heavy atoms', [15, 18, 20, 22, 24, 26, 28]),
        ('rings', 'Rings', [2, 3, 4, 5]),
        ('bertz', 'Bertz complexity', [400, 500, 600, 700, 800, 900]),
    ]
LABEL_FS, TICK_FS = 15, 12


def per_molecule(entries):
    rows = []
    for e in entries:
        mol = Chem.MolFromSmiles(e['smiles'])
        uma = e.get('uma') or {}
        rows.append({
            'smiles': e['smiles'],
            'heavy_atoms': mol.GetNumHeavyAtoms(),
            'rings': rdMolDescriptors.CalcNumRings(mol),
            'bertz': GraphDescriptors.BertzCT(mol),
            'wrong_atoms': not chem.matching_num_atoms(e)[0],
            'rmsd': (best_rmsd(e['smiles'], uma['positions_init'], uma['positions_final'])
                     if uma.get('ok') else np.nan),
        })
    return pd.DataFrame(rows)


def binned(df, col, edges):
    """One row per bin: label, n, fraction with wrong atoms, mean RMSD and its std. error."""
    integer = (df[col] % 1 == 0).all()
    idx = np.digitize(df[col], edges)
    rows = []
    for i in range(len(edges) + 1):
        if i == 0:
            label = f'<{edges[0]}' if not integer else f'≤{edges[0] - 1}'
        elif i == len(edges):
            label = f'≥{edges[-1]}'
        elif integer and edges[i] - edges[i - 1] == 1:
            label = f'{edges[i - 1]}'
        elif integer:
            label = f'{edges[i - 1]}–{edges[i] - 1}'
        else:
            label = f'{edges[i - 1]}–{edges[i]}'
        sub = df[idx == i]
        rmsd = sub['rmsd'].dropna()
        rows.append({'descriptor': col, 'bin': label, 'n': len(sub),
                     'frac_wrong_atoms': sub['wrong_atoms'].mean(),
                     'n_rmsd': len(rmsd), 'rmsd_mean': rmsd.mean(),
                     'rmsd_sem': rmsd.std(ddof=1) / np.sqrt(len(rmsd))})
    return pd.DataFrame(rows)


def plot(tables, name, out, frac_top, rmsd_top):
    color = config.method_colors()[name]
    plt.rcParams.update({'axes.spines.top': False, 'font.size': 10})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

    # Both y scales are shared by the three panels, so each is labelled once.
    for k, (ax, t, (_, xlabel, _)) in enumerate(zip(axes, tables, DESCRIPTORS)):
        x = np.arange(len(t))
        ax.bar(x, t['frac_wrong_atoms'], width=0.7, color=color, alpha=0.35,
               edgecolor=color, linewidth=1)
        for xi, n in zip(x, t['n']):   # bin sizes, so thin bins are not over-read
            ax.text(xi, 0.012 * frac_top, f'n={n}', ha='center', va='bottom',
                    fontsize=9, color='#444444')
        ax.set_ylim(0, frac_top)
        ax.set_xticks(x)
        ax.set_xticklabels(t['bin'], rotation=30, ha='right', rotation_mode='anchor')
        ax.set_xlabel(xlabel, fontsize=LABEL_FS)
        if k == 0:
            ax.set_ylabel('Fraction with wrong atom count  (bars)', fontsize=LABEL_FS - 1)
        ax.tick_params(labelsize=TICK_FS)
        ax.grid(axis='y', alpha=0.25, linewidth=0.6)

        ax2 = ax.twinx()
        ax2.errorbar(x, t['rmsd_mean'], yerr=t['rmsd_sem'], color='#222222', marker='o',
                     markersize=7, markerfacecolor=color, markeredgecolor='#222222',
                     linewidth=1.6, capsize=4)
        ax2.set_ylim(0, rmsd_top)
        if k == len(tables) - 1:
            ax2.set_ylabel('Mean RMSD to UMA-relaxed (Å) ± s.e.  (points)',
                           fontsize=LABEL_FS - 1)
        ax2.tick_params(labelsize=TICK_FS)
        ax2.grid(False)

    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


LABELS = {'z-matrix': 'GeomLlama', 'rdkit': 'RDKit'}


def plot_combined(tables, out):
    """2 x 3: RMSD of every method (top), wrong-atom fraction of the LLM methods (bottom)."""
    colors = config.method_colors()
    llm = [m['name'] for m in config.METHODS]   # RDKit never gets the atoms wrong
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10})
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), sharex='col', sharey='row',
                             constrained_layout=True)
    for k, (_, xlabel, _) in enumerate(DESCRIPTORS):
        top, bot = axes[0, k], axes[1, k]
        first = tables[llm[0]][k]
        x = np.arange(len(first))

        for name, ts in tables.items():
            t = ts[k]
            top.errorbar(x, t['rmsd_mean'], yerr=t['rmsd_sem'], color=colors[name],
                         marker='o', markersize=7, linewidth=2, capsize=4,
                         label=LABELS.get(name, name))

        width = 0.7 / len(llm)
        for j, name in enumerate(llm):
            t = tables[name][k]
            bot.bar(x + (j - (len(llm) - 1) / 2) * width, t['frac_wrong_atoms'],
                    width=width, color=colors[name], alpha=0.75,
                    label=LABELS.get(name, name))
        for xi, n in zip(x, first['n']):   # bin sizes, so thin bins are not over-read
            bot.annotate(f'n={n}', (xi, 0), xytext=(0, 3), textcoords='offset points',
                         ha='center', va='bottom', fontsize=9, color='#222222')
        bot.set_xticks(x)
        bot.set_xticklabels(first['bin'], rotation=30, ha='right', rotation_mode='anchor')
        bot.set_xlabel(xlabel, fontsize=LABEL_FS)
        for ax in (top, bot):
            ax.tick_params(labelsize=TICK_FS)
            ax.grid(axis='y', alpha=0.25, linewidth=0.6)
            ax.grid(axis='x', visible=False)

    every = pd.concat(t for ts in tables.values() for t in ts)
    axes[0, 0].set_ylim(0, 1.1 * (every['rmsd_mean'] + every['rmsd_sem']).max())
    axes[0, 0].set_ylabel('Mean RMSD to UMA-relaxed (Å) ± s.e.', fontsize=LABEL_FS - 1)
    axes[1, 0].set_ylabel(f'Fraction with wrong atom count\n({", ".join(LABELS.get(n, n) for n in llm)})',
                          fontsize=LABEL_FS - 1)
    axes[0, 0].legend(frameon=False, fontsize=TICK_FS + 1, loc='upper left')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--method', choices=config.plot_order(), help='default: all of them')
    args = ap.parse_args()

    # Every method is binned, even when only one is drawn, so that all the figures of a
    # dataset share the same two y scales and can be compared side by side.
    tables = {}
    for name in config.plot_order():
        with open(config.opt_cache_path(name, 'uma'), 'rb') as f:
            df = per_molecule(pickle.load(f))
        tables[name] = [binned(df, col, edges) for col, _, edges in DESCRIPTORS]
    every = pd.concat(t for ts in tables.values() for t in ts)
    frac_top = 1.25 * every['frac_wrong_atoms'].max()
    rmsd_top = 1.15 * (every['rmsd_mean'] + every['rmsd_sem']).max()

    out_dir = f'{config.OUT_ROOT}/figures/{config.DATASET}_uma'
    os.makedirs(out_dir, exist_ok=True)
    for name in ([args.method] if args.method else config.plot_order()):
        stem = f'{out_dir}/complexity_{name}'
        pd.concat(tables[name]).to_csv(f'{stem}.csv', index=False)
        plot(tables[name], name, f'{stem}.png', frac_top, rmsd_top)
        print(f'wrote {stem}.png and .csv')
    if not args.method:
        plot_combined(tables, f'{out_dir}/complexity_combined.png')
        print(f'wrote {out_dir}/complexity_combined.png')


if __name__ == '__main__':
    main()
