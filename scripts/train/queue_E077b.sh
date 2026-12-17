#!/usr/bin/env bash
# E077's phase 2 (docs/experiments/E077_fcgs_part_token.md). Phase 1's reading (12-17 02:44, fixed before any run)
# chose the post-hoc tokens: FMpT, FDpT, FDrpT (E069's checkpoints with a fitted token per part and stream) against
# FM (no tokens), lambda 1e-4 / 4e-4 / 16e-4, seeds 0 and 1, on every part of heldout100b:
#   1. heldout100b drawn by its rule (configs/fcgs/heldout100b.json, once) and fetched, then verified (no GPU);
#   2. the trial (outputs/E077/_trial_phase2, unlogged, used for nothing else; 3.5 GB): FM through
#      gsclab.fcgs_train_heldout and FMpT through gsclab.fcgs_token_train on the first heldout100b scene, coded; the
#      queue stops if either has no results or a stream's coded bits are not 0.995 to 1.15 times its ideal bits
#      (FCGS's coder writes about 8 % more than the ideal for fea: E069's test runs; 0.2-0.3 % for feq and geo);
#   3. the decode checks (mode=decode_check, 7.5 GB): FMpT, FDpT, FDrpT at lambda 4e-4, seed 0, on the first part
#      of the first 3 dev scenes with fitted tokens; the queue stops if any is not exact;
#   4. the 24 evaluations (3.5 GB, one at a time), lambda 4e-4, 1e-4, 16e-4, seeds 0 and 1: FM (gsclab.fcgs_train_heldout,
#      E069's network as it is), FMpT, FDpT, FDrpT (gsclab.fcgs_token_train mode=evaluate), every part of heldout100b,
#      ideal and coded bits, in outputs/E077/phase2/lmb<l>/<arm>_seed<s>;
#   5. the note's block (gsclab.analysis.fcgs_token).
# One job at a time beside the other queues (gsclab.gpuroom; configs/gpu_order.txt ranks e077b right after e077),
# checked twice 30 s apart, reserved in logs/gpu_reservations/e077b.json, capped with GSCLAB_GPU_FRACTION. A job that
# stops without results is tried once more. Resumable (a job whose results.json exists is skipped).
# 2026-12-17 05:30 (before any of these jobs ran; the note's entry of that time): the trial asks 3.5 GB and the decode
# checks 7.5 GB (were 4 and 8). e074c and e074d each hold back 1 GB beyond their 4 GB for their 5 GB jobs, so with
# e069t, e074c, e074d and e084 holding 16 GB the room left is 3.5 GB, and after e069t's last run 7.5 GB: 8 GB would
# wait about a week (E074's and E084's queues run that long) while holding back every queue behind e077b. E069's
# decode check peaked at 5.26 GiB on a 901,351-Gaussian part and passed 5.5 GB only below 1M Gaussians; 7.5 GiB
# leaves 1.7 GiB above the linear 5.84 GiB for 1M. A check that runs out stops the queue (it is not judged).
# 2026-12-17 06:11 (before any evaluation ran): the evaluations ask 3.5 GB (were 4). The trial peaked at 2.90 (FM) and 2.91 GiB
# (FMpT) allocated on heldout100b's first scene (four 1M-Gaussian parts, coded), E069's test runs at 2.96 GiB; with
# 4 GB, the 7.5 GB left after E069's test runs would hold e077b's evaluations and nothing else for 3-4 days (E085's
# 4 GB training behind it); with 3.5 GB both run. An evaluation that runs out is tried once more, then skipped (and
# rerun later at 4 GB).
#   scripts/train/tmux_run.sh e077b scripts/train/queue_E077b.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e077b.json
TOKEN_CONFIG=${ROOT}/configs/fcgs/e077.yaml
E069_CONFIG=${ROOT}/configs/fcgs/e069.yaml
E069=${ROOT}/outputs/E069
OUT=outputs/E077/phase2
DRAW=configs/fcgs/heldout100b.json
STAGING=/datasets/_dl3dv_gs_staging_heldout100b
NEED=3.5
NEED_TRIAL=3.5
NEED_CHECK=7.5
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { .venv/bin/python -m gsclab.gpuroom --jobs "${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
stop() { echo "[$(date -u +%FT%T)] E077 phase 2: $1: stopping"; exit 1; }
direct() {  # out, module, config, overrides...: the module itself (unlogged, the trial), capped, with its peak
    local out=$1 module=$2 config=$3; shift 3
    mkdir -p "${out}"
    GSCLAB_GPU_FRACTION=$(fraction "${NEED_TRIAL}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=disabled \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.capped \
        --gpu-fraction "$(fraction "${NEED_TRIAL}")" --threads 4 --report-peak "${module}" "${config}" \
        "data.model_path=${out}" "$@" < /dev/null
}
job() {  # need, name, module, config, overrides...: one logged job (gsclab.launch), tried twice; 0 when its results exist
    local need=$1 name=$2 module=$3 config=$4; shift 4
    local out="${OUT}/${name}"
    for attempt in 1 2; do
        [[ -f "${out}/results.json" ]] && break
        reserve "${need}"
        echo "[$(date -u +%FT%T)] E077 phase2/${name} starts (reserved ${need} GB, attempt ${attempt})"
        GSCLAB_GPU_FRACTION=$(fraction "${need}") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
            PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m gsclab.launch --exp E077 \
            --name "phase2/${name}" --module "${module}" --config "${config}" --output "${out}" --no-ledger \
            --tags "fcgs,part-token,phase2" -- "$@" < /dev/null
        release
    done
    [[ -f "${out}/results.json" ]]
}

# ---------------------------------------------------------------- 1. heldout100b (no GPU)
[[ -f "${DRAW}" ]] || .venv/bin/python -m gsclab.dl3dv_gs_heldout_more draw heldout100b || stop "the draw failed"
.venv/bin/python -m gsclab.dl3dv_gs_heldout_more fetch heldout100b --staging "${STAGING}" \
    || .venv/bin/python -m gsclab.dl3dv_gs_heldout_more fetch heldout100b --staging "${STAGING}" \
    || stop "heldout100b could not be fetched"
.venv/bin/python -m gsclab.dl3dv_gs_heldout_more verify heldout100b || stop "heldout100b's files do not verify"
echo "[$(date -u +%FT%T)] E077 phase 2: heldout100b fetched and verified"

# ---------------------------------------------------------------- 2. the trial (not used for anything)
TRIAL=${ROOT}/outputs/E077/_trial_phase2
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve "${NEED_TRIAL}"
    echo "[$(date -u +%FT%T)] E077 phase 2 trial starts"
    [[ -f "${TRIAL}/FM/results.json" ]] || direct "${TRIAL}/FM" gsclab.fcgs_train_heldout "${E069_CONFIG}" arm=FM \
        lam=0.0004 seed=0 "scene_set=${DRAW}" limit=1 "checkpoint=${E069}/lmb0.0004/FM_seed0_80k/checkpoint.pt"
    [[ -f "${TRIAL}/FMpT/results.json" ]] || direct "${TRIAL}/FMpT" gsclab.fcgs_token_train "${TOKEN_CONFIG}" \
        mode=evaluate arm=FMpT lam=0.0004 seed=0 "scene_set=${DRAW}" limit=1 coded=true
    release
    .venv/bin/python - "${TRIAL}" <<'PY' || stop "the trial failed"
import json
import sys
from pathlib import Path
trial = Path(sys.argv[1])
streams = ("fea", "feq", "geo")
main = {}
for arm, key in (("FM", "fcgs"), ("FMpT", "fcgs_token")):
    scenes = json.loads((trial / arm / "results.json").read_text())[key]["scenes"]
    assert len(scenes) == 1, (arm, len(scenes))
    (sid, v), = scenes.items()
    for s in streams:
        ratio = v[s]["coded"] / v[s]["ideal"]
        print(f"trial {arm} {sid[:12]} {s}: ideal {v[s]['ideal']:.0f} coded {v[s]['coded']:.0f} ({ratio:.4f}) "
              f"token bits {v[s].get('token_bits', 0)}")
        assert 0.995 < ratio < 1.15, (arm, s, ratio)
    main[arm] = sum(v[s]["ideal"] + v[s].get("token_bits", 0) for s in streams)
print(f"trial: FMpT vs FM on this scene {100 * (main['FM'] - main['FMpT']) / main['FM']:+.3f} % (not used)")
PY
    touch "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E077 phase 2 trial passed"
fi

# ---------------------------------------------------------------- 3. the decode checks (8 GB)
for arm in FMpT FDpT FDrpT; do
    name="check/lmb0.0004/${arm}_seed0"
    job "${NEED_CHECK}" "${name}" gsclab.fcgs_token_train "${TOKEN_CONFIG}" mode=decode_check arm=${arm} lam=0.0004 \
        seed=0 dev_scenes=3 || stop "${name} failed twice"
    .venv/bin/python -c "import json, sys; sys.exit(0 if json.load(open('${OUT}/${name}/results.json'))['fcgs_token']['all_equal'] else 1)" \
        || stop "${name}: the decode check is not exact"
    echo "[$(date -u +%FT%T)] E077 phase2/${name} exact"
done

# ---------------------------------------------------------------- 4. the 24 evaluations (4 GB)
for lam in 0.0004 0.0001 0.0016; do
    for seed in 0 1; do
        job "${NEED}" "lmb${lam}/FM_seed${seed}" gsclab.fcgs_train_heldout "${E069_CONFIG}" arm=FM lam=${lam} \
            seed=${seed} "scene_set=${DRAW}" "checkpoint=${E069}/lmb${lam}/FM_seed${seed}_80k/checkpoint.pt" \
            || echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/FM_seed${seed} failed twice: skipped"
        for arm in FMpT FDpT FDrpT; do
            job "${NEED}" "lmb${lam}/${arm}_seed${seed}" gsclab.fcgs_token_train "${TOKEN_CONFIG}" mode=evaluate \
                arm=${arm} lam=${lam} seed=${seed} "scene_set=${DRAW}" coded=true \
                || echo "[$(date -u +%FT%T)] E077 phase2/lmb${lam}/${arm}_seed${seed} failed twice: skipped"
        done
    done
done

# ---------------------------------------------------------------- 5. the block
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.fcgs_token
echo "[$(date -u +%FT%T)] E077 phase 2 done"
