#!/usr/bin/env bash
# E073 (docs/experiments/E073_pool_aligned_transfer.md): in the space E035's shared render set aligns (S128, frozen,
# with the scene's FiLM), does a mask head learnt on twelve DL3DV scenes move to other scenes? E070's pre-registered
# branch (G70 and C70 held, H70 failed). New runs on E055's twelve DL3DV scenes (E041's six, then E046's first six),
# with E041's DL3DV settings (model.physical_voxel_size=0.0, data.data_device=cpu):
#   1. the trial: the first scene at 1/4 resolution, A-S128F for 600 iterations and SBF for 600 iterations from it
#      (ledger and decode checks), then the probe's new code with that run as the source of one target;
#   2. A-S128F (gsclab.models.scaffold_film: S128 frozen, the scene's FiLM; E042's stage A), 12 runs, 6.0 GB each;
#   3. SBF (gsclab.models.cosa_shared_film, lambda 0.002, codec seed 0; E042's stage B and E070), 12 runs, the GPU
#      share from the stage's anchors (E055's S4: up to 150k 7.8 GB, up to 300k 9.6 GB, else 11.0 GB);
#   4. the probe (gsclab.probes.transfer_pool, 1.5 GB) on E070's six S targets, and the note's tables
#      (gsclab.analysis.transfer_pool).
# A job that stops without results is tried once more with 1.5 GB more; a second failure stops the queue (the probe
# needs all twelve sources). One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart;
# reserved in logs/gpu_reservations/e073.json; capped with GSCLAB_GPU_FRACTION). Resumable (finished steps skipped).
#   scripts/train/tmux_run.sh e073 scripts/train/queue_E073.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION="${ROOT}/logs/gpu_reservations/e073.json"   # absolute: the probe step runs from COSA's folder
CARD_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{print $1 / 1024}')
trap 'rm -f "${RESERVATION}"' EXIT
room() { "${ROOT}/.venv/bin/python" -m gsclab.gpuroom --jobs "${ROOT}/${JOBS}" --need "$1" > /dev/null; }
reserve() {
    until room "$1" && sleep 30 && room "$1"; do sleep 120; done
    mkdir -p "$(dirname "${RESERVATION}")"
    echo "{\"pid\": $$, \"gb\": $1}" > "${RESERVATION}"
}
release() { rm -f "${RESERVATION}"; }
fraction() { awk -v n="$1" -v c="${CARD_GB}" 'BEGIN { printf "%.3f", n / c }'; }
DL3DV=/datasets/DL3DV
S128=${ROOT}/outputs/E035/shared/s128/shared_mlp.pt
[[ -f "${S128}" ]] || { echo "[$(date -u +%FT%T)] E073: no shared set ${S128}: stopping"; exit 1; }
DL3DV_SETTINGS=(model.physical_voxel_size=0.0 data.data_device=cpu)
STAGE=("shared.mlp=${S128}" shared.film=true)              # A-S128F (E042's stage A)
FILM=("model.shared_mlp=${S128}" model.shared_film=true)   # SBF (E042's stage B, E070)
SCENES=(074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd   # E041's six (S128 was learnt on them)
        43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334
        6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad
        9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe
        a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee
        bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123
        4309efd5678aa6cf8b039cbd1a68b5e60d7af6da79b675ee5e5ce16caff6d716   # E046's first six (it was not)
        a06d96bf0e3499f1c2cb206093b596faf3d2723d7010539e040a6a25acaefd12
        a54a280853ad7f4c98156a30d1864ee905b9b23081329856bab07936a34f29e4
        c3419fd9fafc4e05ccac9eabd99a0c58a70d133ca6b251893211bea7d05d6449
        797fb920781ea34e5ae51c9b26b2c09d6ef178337e2a96541bf0eaca5a96dba7
        2624272e8c77dbf4a7250c5969082f0825efdd03dabac581fd582c2306e1820d)
gb_for_anchors() { awk -v n="$1" 'BEGIN { print (n <= 150000 ? 7.8 : (n <= 300000 ? 9.6 : 11.0)) }'; }
anchors() { .venv/bin/python -c "import sys; from gsclab.dl3dv import anchors; print(anchors(sys.argv[1]))" "$1"; }
ledger_check() {  # run dir: the trial's (unlogged) run; writes ledger.json as gsclab.launch does (the probe reads it)
    .venv/bin/python - "$1" <<'PY'
import json
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
(run / "ledger.json").write_text(json.dumps(parts, indent=2))
print(f"ledger OK: {run.name} {parts['total']} B (render MLP {parts['render_mlp']} B)")
PY
}
cosa() {  # gb module [args...]: a direct (unlogged) trial job in COSA's folder
    local gb=$1 module=$2
    shift 2
    (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction "${gb}")" --threads 4 --report-peak "${module}" "$@" \
        < /dev/null)
}
launch() {  # gb name module output result [gsclab.launch args...]: one logged job, tried once more with 1.5 GB more
    local gb=$1 name=$2 module=$3 output=$4 result=$5
    shift 5
    for try in 1 2; do
        [[ -f "${result}" ]] && return 0
        if [[ -d "${output}" ]]; then            # a run that stopped part way: keep its log, start it again
            mkdir -p logs/failed_runs/E073
            cp "${output}/stdout.log" "logs/failed_runs/E073/$(basename "$(dirname "${output}")")_$(basename "${output}")_$(date -u +%H%M%S).log" 2>/dev/null
            rm -rf "${output}"
        fi
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E073 ${name} starts (reserved ${gb} GB)"
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
            --exp E073 --name "${name}" --module "${module}" --output "${output}" "$@" < /dev/null
        release
        gb=$(awk -v g="${gb}" 'BEGIN { print g + 1.5 }')
    done
    [[ -f "${result}" ]] || { echo "[$(date -u +%FT%T)] E073 ${name} failed twice: stopping"; exit 1; }
}
probe() {  # [gsclab.probes.transfer_pool args...]: the probe with a 1.5 GB reservation
    reserve 1.5
    echo "[$(date -u +%FT%T)] E073 probe $* starts (reserved 1.5 GB)"
    cd third_party/COSA-GS                     # COSA's modules read their configs from here
    PYTHONPATH="${ROOT}/src:$(pwd)" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ../../.venv/bin/python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer_pool "$@" \
        < /dev/null 2>&1 | grep --line-buffered -v -i "warning\|laspy\|detach()\|return float"
    local status=${PIPESTATUS[0]}           # the probe's own exit (grep's is 1 when every line is filtered)
    cd "${ROOT}"
    release
    [[ ${status} -eq 0 ]] || { echo "[$(date -u +%FT%T)] E073 probe $* failed (exit ${status}): stopping"; exit 1; }
}

# ---------------------------------------------------------------- 1. trial (not used for the verdict)
TRIAL=outputs/E073/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve 5
    echo "[$(date -u +%FT%T)] E073 trial starts"
    scene=${SCENES[0]}
    stage="${ROOT}/${TRIAL}/scaffold"
    [[ -f "${stage}/point_cloud/iteration_600/shared_mlp.json" ]] || { rm -rf "${stage}"; cosa 5 gsclab.models.scaffold_film \
        config/scaffold15k_mipnerf360.yaml "data.root=${DL3DV}" "data.scene=${scene}" "data.model_path=${stage}" \
        data.resolution=4 "${DL3DV_SETTINGS[@]}" train.iterations=600 "${STAGE[@]}"; }
    [[ -f "${stage}/point_cloud/iteration_600/shared_mlp.json" ]] || { echo "[$(date -u +%FT%T)] E073 trial: A-S128F failed: stopping"; release; exit 1; }
    dev="${ROOT}/${TRIAL}/codec"
    [[ -f "${dev}/results.json" ]] || { rm -rf "${dev}"; cosa 5 gsclab.models.cosa_shared_film config/codec30k_mipnerf360.yaml \
        "${FILM[@]}" "data.source_path=${DL3DV}/${scene}" "data.scaffold_model=${stage}/point_cloud/iteration_600" \
        "data.model_path=${dev}" data.resolution=4 "${DL3DV_SETTINGS[@]}" train.iterations=600 \
        "train.offset_mask_prune_iterations=[400]" train.lambda_rate=0.002 train.seed=0 train.eval_interval=0; }
    release
    [[ -f "${dev}/results.json" ]] || { echo "[$(date -u +%FT%T)] E073 trial: SBF failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_shared_film"}' > "${dev}/launch.json"
    ledger_check "${dev}" || { echo "[$(date -u +%FT%T)] E073 trial: ledger check failed: stopping"; exit 1; }
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${dev}" < /dev/null \
        || { echo "[$(date -u +%FT%T)] E073 trial: decode_check failed: stopping"; exit 1; }
    probe --trial "${dev}" --only E042/mipnerf360/counter
    .venv/bin/python - "${TRIAL}/probe/E042__mipnerf360__counter__shared_film_lmb0.002_s128f_seed0.json" <<'PY' \
        || { echo "[$(date -u +%FT%T)] E073 trial: the probe's report is incomplete: stopping"; exit 1; }
import json, sys
report = json.load(open(sys.argv[1]))
assert report["self_from"] == "E070" and {"S4S", "N4a"} <= set(report)
assert {"ms_calibrated", "ms_dict_calibrated", "me_calibrated", "fe_calibrated"} <= set(report["S4S"])
print("trial probe OK:", {k: report[k]["ms_calibrated"] for k in ("S4S", "N4a")}, "ledger", report["ledger_mask"])
PY
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E073 trial passed (A-S128F and SBF on a DL3DV scene at 1/4 resolution, ledger, decode and probe checks)"
fi

# ---------------------------------------------------------------- 2. A-S128F on the twelve DL3DV scenes
for scene in "${SCENES[@]}"; do
    out=${ROOT}/outputs/E073/scaffold15k_s128f/dl3dv/${scene:0:16}
    [[ -f "${out}/results.json" && -f "${out}/point_cloud/iteration_15000/shared_mlp.json" ]] && continue
    launch 6.0 "A-S128F dl3dv/${scene:0:16}" gsclab.models.scaffold_film "${out}" "${out}/results.json" \
        --config config/scaffold15k_mipnerf360.yaml --job-type scaffold --tags "e073,dl3dv,scaffold15k_s128f" --no-ledger -- \
        "data.root=${DL3DV}" "data.scene=${scene}" "${DL3DV_SETTINGS[@]}" "${STAGE[@]}"
    [[ -f "${out}/point_cloud/iteration_15000/shared_mlp.json" ]] \
        || { echo "[$(date -u +%FT%T)] E073 A-S128F dl3dv/${scene:0:16}: no shared_mlp.json: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E073 A-S128F dl3dv/${scene:0:16} done"
done

# ---------------------------------------------------------------- 3. SBF from each stage
for scene in "${SCENES[@]}"; do
    sg=${ROOT}/outputs/E073/scaffold15k_s128f/dl3dv/${scene:0:16}/point_cloud/iteration_15000
    out=${ROOT}/outputs/E073/dl3dv/${scene:0:16}/shared_film_lmb0.002_s128f_seed0
    [[ -f "${out}/results.json" ]] && continue
    gb=$(gb_for_anchors "$(anchors "${sg}/point_cloud.ply")")
    launch "${gb}" "SBF dl3dv/${scene:0:16}" gsclab.models.cosa_shared_film "${out}" "${out}/results.json" \
        --config config/codec30k_mipnerf360.yaml --job-type codec --float-codec --tags "e073,dl3dv,shared-film,lmb0.002" -- \
        "data.source_path=${DL3DV}/${scene}" "data.scaffold_model=${sg}" "${DL3DV_SETTINGS[@]}" \
        train.lambda_rate=0.002 "${FILM[@]}" train.seed=0
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" < /dev/null \
        || { echo "[$(date -u +%FT%T)] E073 SBF dl3dv/${scene:0:16}: decode_check failed: stopping"; exit 1; }
    echo "[$(date -u +%FT%T)] E073 SBF dl3dv/${scene:0:16} done"
done

# ---------------------------------------------------------------- 4. the probe and the note's tables
probe
CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.transfer_pool
echo "[$(date -u +%FT%T)] E073 probe done"
echo "[$(date -u +%FT%T)] E073 queue done"
