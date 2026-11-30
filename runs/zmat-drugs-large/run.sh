#!/bin/bash
# Regenerate the Ro4 and Ro5 geometries with THGLab/Llama-3.1-8B-GeomLlama-zmat-Drugs-Large,
# relax them with UMA and build the figures. Everything lands under runs/zmat-drugs-large/.
#
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index; vLLM 0.18 rejects UUIDs> bash runs/zmat-drugs-large/run.sh [smoke]
#
# VLLM_ENV / UMA_ENV: python environments with vllm and with fairchem-core (see README).
# "smoke" generates 4 molecules x 2 conformers and stops, to check the model loads.
set -uo pipefail
cd "$(dirname "$0")/../.."
export SYNTH_RUN=zmat-drugs-large PYTHONPATH=src PYTHONUNBUFFERED=1
# This node has a dead GPU, which makes vLLM's NVML start-up probe raise; the vLLM
# environment carries a one-line patch (vllm/platforms/cuda.py) that honours VLLM_NO_NVML=1.
export VLLM_NO_NVML=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
VLLM_ENV=${VLLM_ENV:-../.venv-vllm}
UMA_ENV=${UMA_ENV:-../.venv-uma}
LOGS=runs/$SYNTH_RUN/logs; mkdir -p "$LOGS"

if [ "${1:-}" = smoke ]; then
    exec "$VLLM_ENV/bin/python" -m synth.generate --from-smiles-file --limit 4 --n 2 \
        --no-canonical --gpu-mem 0.5
fi

analyse() {   # UMA relaxation + figures for one dataset; shares the GPU with generation
    export SYNTH_DATASET=$1
    mkdir -p "runs/$SYNTH_RUN/cache/$1"
    # RDKit's geometries depend only on the SMILES, which are the published ones: reuse
    # the published relaxations instead of repeating them.
    cp -n "cache/$1/uma_rdkit.pkl" "runs/$SYNTH_RUN/cache/$1/uma_rdkit.pkl"
    "$UMA_ENV/bin/python" -W ignore -m synth.uma_stage --method z-matrix &&
    SYNTH_OPTIMIZER=uma "$UMA_ENV/bin/python" -W ignore -m synth.plots &&
    "$UMA_ENV/bin/python" -W ignore -m synth.complexity_plot
}

for ds in 1k_smiles_ro4 1k_smiles_ro5; do
    out=runs/$SYNTH_RUN/results/$ds/generations_z-matrix.json
    if [ ! -s "$out" ]; then
        SYNTH_DATASET=$ds "$VLLM_ENV/bin/python" -m synth.generate --full --gpu-mem 0.75 \
            > "$LOGS/generate_$ds.log" 2>&1 || { echo "generation failed: $ds"; exit 1; }
    fi
    ( analyse "$ds" > "$LOGS/analyse_$ds.log" 2>&1; echo "analyse $ds exit $?" ) &
done
wait
echo ALL DONE
