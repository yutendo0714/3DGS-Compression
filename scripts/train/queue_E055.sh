#!/usr/bin/env bash
# E055 (docs/experiments/E055_transfer_probe.md): the representations the transfer probe needs beyond the existing O3
# runs, all codec runs as O3 (gsclab.models.cosa_orbit, rotation + channel steps, lambda 0.002, codec seed 0, 30K):
#   1. the trial: O3 on one DL3DV scene at 1/4 resolution for 600 iterations (prune at 300), ledger and decode checks;
#   2. counter, kitchen, bonsai: Scaffold-GS 15K again with train.seed=1 (official scaffold.train, settings otherwise
#      as outputs/scaffold15k), then O3 from it (S2: the same content from another starting point);
#   3. twelve DL3DV scenes (E041's six, then E046's first six accepted): O3 from their existing Scaffold-GS 15K with
#      E041's DL3DV settings (model.physical_voxel_size=0.0, data.data_device=cpu) (S4: the pool).
# One job at a time beside the other queues (gsclab.gpuroom, checked twice 30 s apart; reserved in
# logs/gpu_reservations/e055.json; capped with GSCLAB_GPU_FRACTION); a job that stops without results is tried once
# more with 1.5 GB more. Resumable.
#   scripts/train/tmux_run.sh e055 scripts/train/queue_E055.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$(pwd)
JOBS=scripts/train/E032.jobs.jsonl
RESERVATION=logs/gpu_reservations/e055.json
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
DL3DV=/datasets/DL3DV
O3=(model.orbit_rotation=true model.orbit_channel_steps=true)
DL3DV_SETTINGS=(model.physical_voxel_size=0.0 data.data_device=cpu)
E041_SCENES=(074b65972001df859504b51561de914b800856c49debd41ded904ed1b2e196bd
             43975facb299a5806ef8dff56bef08a7992c23fc6246aff203e1894b8c56a334
             6fbb0354e2b939279dfe3e25a1d94217e9daa94da7377efeb0a39ded1dfe27ad
             9689fea83d4cb285a0c58c9fa4fab8d6bc7c24ccd304b40a1f6dd894856ea1fe
             a9b62a7796b03c591b1cf55f4dcd7b26e39853eb4ab9c1ea7143785a269feeee
             bc292846ddda1896ed49dca9adb6d12b997a84846b53e4b4d13d150dbd4ae123)
E046_SCENES=(4309efd5678aa6cf8b039cbd1a68b5e60d7af6da79b675ee5e5ce16caff6d716
             a06d96bf0e3499f1c2cb206093b596faf3d2723d7010539e040a6a25acaefd12
             a54a280853ad7f4c98156a30d1864ee905b9b23081329856bab07936a34f29e4
             c3419fd9fafc4e05ccac9eabd99a0c58a70d133ca6b251893211bea7d05d6449
             797fb920781ea34e5ae51c9b26b2c09d6ef178337e2a96541bf0eaca5a96dba7
             2624272e8c77dbf4a7250c5969082f0825efdd03dabac581fd582c2306e1820d)
declare -A GB=([counter]=7.8 [kitchen]=9.0 [bonsai]=9.6)               # O3's shares (E039)
gb_for_anchors() { awk -v n="$1" 'BEGIN { print (n <= 150000 ? 7.8 : (n <= 300000 ? 9.6 : 11.0)) }'; }
anchors() { .venv/bin/python -c "import sys; from gsclab.dl3dv import anchors; print(anchors(sys.argv[1]))" "$1"; }

launch() {  # gb name module output [launch args...] -- [overrides...]: one logged job, retried once with 1.5 GB more
    local gb=$1 name=$2 module=$3 output=$4
    shift 4
    local result="${output}/results.json"
    [[ ${module} == scaffold.train ]] && result="${output}/point_cloud/iteration_15000/point_cloud.ply"
    for try in 1 2; do
        [[ -f "${result}" ]] && return 0
        if [[ -d "${output}" ]]; then            # a run that stopped part way: keep its log, start it again
            mkdir -p logs/failed_runs/E055
            cp "${output}/stdout.log" "logs/failed_runs/E055/$(basename "${output}")_$(date -u +%H%M%S).log" 2>/dev/null
            rm -rf "${output}"
        fi
        reserve "${gb}"
        echo "[$(date -u +%FT%T)] E055 ${name} starts (reserved ${gb} GB)"
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GSCLAB_GPU_FRACTION=$(fraction "${gb}") .venv/bin/python -m gsclab.launch \
            --exp E055 --name "${name}" --module "${module}" --output "${output}" "$@" < /dev/null
        release
        gb=$(awk -v g="${gb}" 'BEGIN { print g + 1.5 }')
    done
    [[ -f "${result}" ]] || { echo "[$(date -u +%FT%T)] E055 ${name} failed twice: skipped"; return 1; }
}
codec_done() {  # output: decode check after a codec run
    [[ -f "$1/results.json" ]] && CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "$1" < /dev/null
}

# ---------------------------------------------------------------- 1. trial (not used for anything)
TRIAL=outputs/E055/_trial
if [[ ! -f "${TRIAL}/checked" ]]; then
    reserve 4.5
    echo "[$(date -u +%FT%T)] E055 trial starts"
    scene=${E041_SCENES[0]}
    out="${ROOT}/${TRIAL}/dl3dv_quarter"
    [[ -f "${out}/results.json" ]] || (cd third_party/COSA-GS && PYTHONPATH="${ROOT}/src:$(pwd)" WANDB_MODE=disabled \
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ../../.venv/bin/python -m gsclab.capped --gpu-fraction "$(fraction 4.5)" \
        --threads 4 --report-peak gsclab.models.cosa_orbit config/codec30k_mipnerf360.yaml "${O3[@]}" "${DL3DV_SETTINGS[@]}" \
        "data.source_path=${DL3DV}/${scene}" \
        "data.scaffold_model=${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}/point_cloud/iteration_15000" \
        train.lambda_rate=0.002 train.seed=0 data.resolution=4 train.iterations=600 \
        "train.offset_mask_prune_iterations=[300]" train.eval_interval=0 train.log_interval=100 \
        "data.model_path=${out}" < /dev/null) 2>&1 | grep -aE "peak|Error|error" | cut -c1-300
    release
    [[ -f "${out}/results.json" ]] || { echo "[$(date -u +%FT%T)] E055 trial: the DL3DV run failed: stopping"; exit 1; }
    echo '{"module": "gsclab.models.cosa_orbit"}' > "${out}/launch.json"
    .venv/bin/python - "${out}" <<'PY' || { echo "[$(date -u +%FT%T)] E055 trial: ledger check failed: stopping"; exit 1; }
import sys
from pathlib import Path
from gsclab.bitstream import components, ledger_for_run
run = Path(sys.argv[1])
parts = ledger_for_run(run, int_codec=False)
assert sum(components(parts).values()) == len((run / "scene.bin").read_bytes())
print(f"trial ledger OK: {parts['total']} B")
PY
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m gsclab.analysis.decode_check "${out}" < /dev/null \
        || { echo "[$(date -u +%FT%T)] E055 trial: decode_check failed: stopping"; exit 1; }
    date -u +%FT%T > "${TRIAL}/checked"
    echo "[$(date -u +%FT%T)] E055 trial passed (O3 on a DL3DV scene at 1/4 resolution, ledger and decode checks)"
fi

# ---------------------------------------------------------------- 2. S2: Scaffold-GS again with seed 1, then O3
for scene in counter kitchen bonsai; do
    sg="${ROOT}/outputs/E055/scaffold15k_seed1/mipnerf360/${scene}"
    launch 6.0 "scaffold15k_seed1/mipnerf360/${scene}" scaffold.train "${sg}" --config config/scaffold15k_mipnerf360.yaml \
        --job-type scaffold --tags "e055,scaffold15k,seed1,mipnerf360,${scene}" --no-ledger -- \
        "data.root=${ROOT}/data/mipnerf360" "data.scene=${scene}" train.seed=1 || continue
    out="${ROOT}/outputs/E055/mipnerf360/${scene}/orbit_lmb0.002_rotsteps_sg1_seed0"
    launch "${GB[$scene]}" "mipnerf360/${scene}/orbit_lmb0.002_rotsteps_sg1_seed0" gsclab.models.cosa_orbit "${out}" \
        --config config/codec30k_mipnerf360.yaml --job-type codec --float-codec \
        --tags "cosa-orbit,mipnerf360,${scene},lmb0.002,e055,scaffold-seed1" -- \
        "data.source_path=${ROOT}/data/mipnerf360/${scene}" "data.scaffold_model=${sg}/point_cloud/iteration_15000" \
        train.lambda_rate=0.002 "${O3[@]}" train.seed=0 && codec_done "${out}"
    echo "[$(date -u +%FT%T)] E055 S2 ${scene} done"
done

# ---------------------------------------------------------------- 3. S4: O3 on twelve DL3DV scenes
for scene in "${E041_SCENES[@]}" "${E046_SCENES[@]}"; do
    stage_dir="${ROOT}/outputs/E041/scaffold15k/dl3dv/${scene:0:16}"
    [[ -d "${stage_dir}" ]] || stage_dir="${ROOT}/outputs/E046/scaffold15k/dl3dv/${scene:0:16}"
    sg="${stage_dir}/point_cloud/iteration_15000"
    gb=$(gb_for_anchors "$(anchors "${sg}/point_cloud.ply")")
    out="${ROOT}/outputs/E055/dl3dv/${scene:0:16}/orbit_lmb0.002_rotsteps_seed0"
    launch "${gb}" "dl3dv/${scene:0:16}/orbit_lmb0.002_rotsteps_seed0" gsclab.models.cosa_orbit "${out}" \
        --config config/codec30k_mipnerf360.yaml --job-type codec --float-codec \
        --tags "cosa-orbit,dl3dv,lmb0.002,e055" -- \
        "data.source_path=${DL3DV}/${scene}" "data.scaffold_model=${sg}" "${DL3DV_SETTINGS[@]}" \
        train.lambda_rate=0.002 "${O3[@]}" train.seed=0 && codec_done "${out}"
    echo "[$(date -u +%FT%T)] E055 S4 dl3dv ${scene:0:16} done"
done
echo "[$(date -u +%FT%T)] E055 queue done"
