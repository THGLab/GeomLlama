"""Stage 2 (alternative): relax the published structures with UMA instead of xTB.

    python -m synth.uma_stage --all                 # every configured method + rdkit
    python -m synth.uma_stage --method z-matrix
    SYNTH_OPTIMIZER=uma python -m synth.plots       # figures -> figures/<dataset>_uma/

Input geometries are read from the xTB caches (cache/<dataset>/xtb_<name>.pkl), so conformer
selection and the RDKit embedding are exactly the published ones; only the optimizer
changes. Under SYNTH_RUN=<run> the model's structures come from that run's own generations
(python -m synth.generate --full) instead, and everything is written under runs/<run>/. Each entry gains a 'uma' result with the same keys and units as its 'xtb' result
(Hartree, Angstrom) and the list is written to cache/<dataset>/uma_<name>.pkl.

Unlike the xTB stage, which ran everything neutral, UMA is given each molecule's net charge
and spin multiplicity from its SMILES. Structures whose atoms do not match their SMILES are
not relaxed at all: they are not the intended molecule, so neither is defined for them.

Several workers share one GPU, each holding its own copy of the model. The pool is spawned,
and fairchem/ase are imported only inside the workers, so the parent never touches CUDA.
"""
import argparse
import multiprocessing as mp
import os
import pickle

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm

from . import chem, config

EV_PER_HARTREE = 27.211386245988
_CALC = None   # one calculator per worker process


def charge_and_spin(smiles):
    """(net charge, spin multiplicity) implied by the SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.GetFormalCharge(mol), 1 + Descriptors.NumRadicalElectrons(mol)


def relax(entry):
    """LBFGS relaxation of entry['coords'] ([[element, x, y, z], ...]) with _CALC."""
    from ase import Atoms
    from ase.optimize import LBFGS

    charge, spin = charge_and_spin(entry['smiles'])
    start = np.array([[float(v) for v in row[1:4]] for row in entry['coords']])
    atoms = Atoms(symbols=[row[0] for row in entry['coords']], positions=start)
    atoms.info.update(charge=charge, spin=spin)   # read by fairchem's omol task
    atoms.calc = _CALC

    energies = []                                 # eV, one per step including step 0
    opt = LBFGS(atoms, logfile=None)
    opt.attach(lambda: energies.append(float(atoms.get_potential_energy())))
    converged = opt.run(fmax=config.UMA_FMAX, steps=config.UMA_MAX_STEPS)
    e_init, e_final = energies[0] / EV_PER_HARTREE, energies[-1] / EV_PER_HARTREE
    return {
        'ok': True,
        'energy_init': e_init, 'energy_final': e_final, 'energy_drop': e_init - e_final,
        'converged': bool(converged), 'n_iter': len(energies) - 1,
        'positions_init': start, 'positions_final': atoms.get_positions(),
        'numbers': atoms.get_atomic_numbers().astype(np.int32),
        'fmax_final': float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
        'charge': charge, 'spin': spin,
    }


def _init_worker():
    global _CALC
    import logging
    logging.disable(logging.WARNING)   # fairchem logs a banner per model load
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    predictor = pretrained_mlip.get_predict_unit(
        config.UMA_MODEL, inference_settings=config.UMA_INFERENCE, device='cuda')
    _CALC = FAIRChemCalculator(predictor, task_name=config.UMA_TASK)


def _worker(job):
    idx, entry = job
    if not entry.get('parse_ok') or not entry.get('coords'):
        return idx, {'ok': False, 'error': 'parse failed'}
    if not chem.matching_num_atoms(entry)[0]:
        return idx, {'ok': False, 'error': 'atom mismatch'}
    try:
        return idx, relax(entry)
    except Exception as ex:   # one bad molecule must not kill the batch
        return idx, {'ok': False, 'error': f'{type(ex).__name__}: {ex}'[:500]}


def load_inputs(name):
    """The structures to relax, in the entry schema {smiles, raw_text, coords, parse_ok}."""
    published = f'{config.PUBLISHED_CACHE_DIR}/xtb_{name}.pkl'
    if not config.RUN or name == config.RDKIT_NAME:
        # The published selection. RDKit's geometries depend only on the SMILES, which a run
        # shares with the published set, so a run reuses them too.
        with open(published, 'rb') as f:
            return pickle.load(f)
    # A run: this checkpoint's own generations, selected by the same rule as the paper.
    from .xtb_stage import load_selected
    return load_selected(next(m for m in config.METHODS if m['name'] == name))


def run(name, force=False):
    out = config.opt_cache_path(name, 'uma')
    if os.path.exists(out) and not force:
        print(f'[{name}] cached -> {out}  (--force to recompute)')
        return
    entries = load_inputs(name)

    with mp.get_context('spawn').Pool(config.UMA_WORKERS, initializer=_init_worker) as pool:
        for idx, result in tqdm(pool.imap_unordered(_worker, list(enumerate(entries))),
                                total=len(entries), desc=f'UMA {name}', mininterval=10):
            entries[idx]['uma'] = result

    ok = [e['uma'] for e in entries if e['uma']['ok']]
    print(f'[{name}] ran {len(ok)}/{len(entries)}, '
          f'converged {sum(r["converged"] for r in ok)}, '
          f'charged {sum(r["charge"] != 0 for r in ok)}, '
          f'non-singlet {sum(r["spin"] != 1 for r in ok)}')
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(entries, f)
    print(f'[{name}] wrote {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--method', choices=config.plot_order())
    ap.add_argument('--all', action='store_true', help='every configured method + rdkit')
    ap.add_argument('--force', action='store_true', help='recompute even if cached')
    args = ap.parse_args()
    if not (args.all or args.method):
        ap.error('pass --all or --method')
    for name in (config.plot_order() if args.all else [args.method]):
        run(name, args.force)


if __name__ == '__main__':
    main()
