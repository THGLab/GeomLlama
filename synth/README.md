# `synth/` — SmileyLlama -> geometry -> UMA

Produces the drug-like-molecule figures of *"How Well Can Frontier Large Language Models
Generate Structures?"* (Cavanagh, Arnold, Alteri, Gritsevskiy, Head-Gordon; arXiv:2607.13350).

**This is the pipeline for the revised paper, not for arXiv v1.** Three things changed:

| | arXiv v1 | now |
|---|---|---|
| geometry model | `THGLab/Llama-3.1-8B-GeomLlama-zmatrix` (GEOM hybrid) | `THGLab/Llama-3.1-8B-GeomLlama-zmat-Drugs-Large`, pinned to commit `0db4f9a9` (`config.DEFAULT_MODEL_REVISION`) |
| relaxation | GFN2-xTB, everything neutral | UMA (`uma-s-1p2p1`, OMol25 task), real charge and spin |
| RMSD | Kabsch + graph-symmetry search | plain all-atom Kabsch |

The v1 code and its documentation are at commit `fb94dcf`. The v1 generations and xTB caches are
not in this tree.

| Figure | Command | Output |
|---|---|---|
| Ro4 panel | `python -m synth.plots` | `figures/1k_smiles_ro4_uma/combined_panel.png` |
| Ro5 panel | `SYNTH_DATASET=1k_smiles_ro5 python -m synth.plots` | `figures/1k_smiles_ro5_uma/combined_panel.png` |
| Complexity (Ro4 / Ro5) | `python -m synth.complexity_plot` | `figures/<dataset>_uma/complexity_combined.png` |
| Property distributions | `python -m synth.property_compare` | `figures/property_comparison_3way.png` |

All of these run in seconds from the shipped caches, with no GPU. Everything editable is in
`synth/config.py`.

## The numbers

From `results/<dataset>/generations_z-matrix.json` and `cache/<dataset>/uma_*.pkl`, which are
committed to this repository:

| | Ro4 | Ro5 |
|---|---|---|
| z-matrix atom mismatch | 152/1000 = 15.2% | 221/1000 = 22.1% |
| z-matrix invalid syntax | 0 | 4/1000 = 0.4% |
| z-matrix relaxed / converged | 848 / 828 | 775 / 744 |
| z-matrix median RMSD (pre->post UMA) | 0.2258 A | 0.3232 A |
| rdkit median RMSD | 0.3118 A | 0.3393 A |
| z-matrix median energy drop | 0.0187 Ha | 0.0396 Ha |
| rdkit median energy drop | 0.0628 Ha | 0.0810 Ha |

How they are defined:

- **Conformer selection** is `CONFORMER_SELECTION = 'best_effort'`, as in v1. Per molecule, out of
  the `N_CONFORMERS_PER_SMILES = 10` generations: the first that is atom-matched and clash-free;
  else the last atom-matched one; else the 10th. So "atom mismatch" means **the model never built
  the right atoms in 10 tries**. RDKit gets one conformer (ETKDGv3, seed 42) and cannot mismatch.
- **Atom match is a formula check** (element counts against the SMILES). Connectivity and
  stereochemistry are not checked, so a wrong isomer counts as matched.
- **Atom-mismatched structures are not relaxed or scored.** (The v1 xTB figure did score them.)
- **Invalid syntax** = the selected output did not parse into a molecule. A separate "No UMA"
  category exists for structures UMA itself fails on; it is empty and therefore not drawn.
- **Charge and spin** are taken from each SMILES and passed to UMA.
- **Convergence** is a max-force threshold (0.05 eV/A) under ASE LBFGS, capped at 250 steps.
- **RMSD** is a plain all-atom Kabsch RMSD between the generated and the relaxed geometry. A
  graph-symmetry search needs RDKit's atom order, which Z-matrix output does not have.

`synth.complexity_plot` bins the molecules by heavy-atom count, ring count and Bertz complexity
and plots mean RMSD (+- standard error) and the wrong-atom-count fraction per bin. Heavy atoms and
Bertz complexity are binned into quintiles of the dataset (equal values share a bin).

## Cache vs. regenerate

Two tracks. They must never be confused for one another.

**The cache is the artifact of record.** The plotted molecules cannot be regenerated:
SmileyLlama and the geometry model both sample at `T=1.0` with **no seed anywhere** in the
sampling path. Re-running inference yields a *different, statistically equivalent* set. So
`results/` + `cache/` are the only things that reproduce the figures; regeneration writes under
`runs/<name>/` (see below) and is a fresh sample.

## Stages

| Stage | Command | Cost |
|---|---|---|
| 1. geometry generation | `SYNTH_RUN=<name> python -m synth.generate --full` | GPU, ~20 min per dataset (vLLM) |
| 2. UMA relaxation | `python -m synth.uma_stage --all` | GPU, ~30-50 min per dataset |
| 3. figures | `python -m synth.plots`, `python -m synth.complexity_plot` | seconds |

Stage 2 needs `fairchem-core` and access to the gated UMA weights. Each stage caches; stage 3 is
all you need to rebuild the figures.

> **Cache invalidation is `os.path.exists` only.** Editing `CONFORMER_SELECTION` or the UMA
> settings does **not** invalidate `cache/<dataset>/uma_*.pkl`. Re-run with `--force`.

`SYNTH_OPTIMIZER=xtb` selects the v1 xTB path (`synth.xtb_stage`, then `synth.plots`). Its
z-matrix cache is no longer shipped; the stage rebuilds one from the current generations.

### Runs: regenerating, or another checkpoint

`SYNTH_RUN=<name>` (names and models are listed in `config.RUNS`) regenerates the geometries of
the same SMILES and writes everything under `runs/<name>/`, so a run can never overwrite the
artifacts of record. `runs/zmat-drugs-large/run.sh` is the procedure that produced them:
generation, UMA relaxation and both figures, for Ro4 and Ro5. Its outputs were then moved to the
top-level `results/`, `cache/` and `figures/`. RDKit's geometries depend only on the SMILES, so a
run reuses the existing RDKit relaxations.

## Caveats a reader will otherwise find on their own

- **The Ro4 set is prompt-conditioned, not Ro4-filtered.** Only the prompt changed between the two
  runs; the post-hoc `is_druglike()` check used the **Ro5** thresholds for *both*. **340/1000** Ro4
  molecules violate at least one prompted Ro4 property (71 over 400 Da, 128 over logP 4, 192 over
  4 HBA, 2 over 4 HBD) — measured with the descriptors the notebook's own filter used
  (`Descriptors.MolWt/MolLogP`, `Lipinski.NumHDonors/NumHAcceptors`). That count is sensitive to
  the descriptor choice: `rdMolDescriptors.CalcNumHBA` counts acceptors more liberally and gives
  386/1000. Quote the definition alongside the number.
  The prompt still shifts the distribution hard — median MW 395.4 -> 320.4, MW>400 drops 470 -> 71 —
  so this is a genuine soft-constraint *adherence* result, which is how the paper frames it
  ("prompted with", "better overlap"). It is not a compliance guarantee.
- **The Ro4 molecules live in a file named `ro5_smiles.json`.** The notebook hardcoded that filename
  for both runs, so the sets differ only by parent directory (`results/1k_smiles_ro4/` vs
  `results/1k_smiles_ro5/`). Not a typo. Renaming would break the published caches.
- Both sets are internally consistent with the filter that was actually applied: **1000/1000** Ro4
  and **1000/1000** Ro5 molecules pass the notebook's Ro5 `is_druglike()` check.
- The two SMILES sets share only **11 of 1000** molecules; they are genuinely distinct populations.

## Why the stages are separate processes

The original notebook hung, for two structural reasons — both fixed by running the heavy stages as
separate processes:

1. **Forking a process pool after CUDA is initialized.** xTB forks 56 workers and RDKit embedding
   forks more, but the kernel had already loaded vLLM. A forked child inherits a broken CUDA context
   and hangs; the parent then blocks forever in `as_completed`.
   -> `synth/chem.py` and `synth/xtb_stage.py` never import torch, and the pool uses **spawn**.
2. **vLLM does not reliably release GPU memory between in-process model loads.** `del engine;
   torch.cuda.empty_cache()` does not tear down its workers.
   -> Each model loads in a **fresh subprocess** that exits.

Corollary: `synth/plots.py` cannot hang — no GPU, no forking, `Agg` backend.

## Bugs found in the original notebook

- **xTB results were never cached.** It recomputed hours of optimization on every run and persisted
  only at the metrics step, to a fixed `full_results_<name>.pkl` — so re-running the notebook
  silently destroyed the previous xTB run. The single most expensive footgun in the pipeline.
- **A silent fall-through**: `by_smiles = method_bysmiles.get('template_fh', ...)` never matched
  (the methods are named `templated_z-matrix` / `z-matrix`), so it always defaulted to the first
  method by accident.
- The post-hoc `ok()` hardness filter ran *after* xTB and silently narrowed the plotted population
  (heavy<30, HBA<8, aromatic rings<4, FractionCSP3<0.6) while the figures implied the full set.
  **Removed** — it was never used for any published figure.
- The Ro4 notebook config had **both** models set to `steelblue`, so they'd have been
  indistinguishable in the overlay.

## Colors

`#4682B4` / `#D95F02`, validated with `synth/_validate_palette.py`: CIEDE2000 >= 46 under normal,
deuteranopia, protanopia and tritanopia; both >= 3:1 contrast on white. S3's three-way palette
(`#2196F3` / `#E91E63` / `#1B5E20`) is validated separately — the dark green separates by
**lightness**, because a mid-green collapses against blue under tritanopia (dE=1.6). Re-run the
validator if you add or change a series.
