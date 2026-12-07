#!/usr/bin/env bash
# =============================================================================
# Full 5-stage SuperMimic x SUGAR (v2-speed-opt) training for CarryBox on 4090 (48GB):
#   Stage 1: SuperMimic Refiner (890D + 123D SE(2) WM + 32-step BPTT, 5001 iters)
#   Stage 2: Refiner Rollout -> rl_dataset
#   Stage 3: SuperMimic Tracker (510D + 32-step BPTT + annealed Teacher BC, 5001 iters)
#   Stage 4: Tracker Rollout -> Zarr il_dataset
#   Stage 5: Diffusion Generator (sugar_il, 1001 epochs)
#
# Launch via trainreg inside tmux:
#   bash scripts/server/launch_trainreg_stage.sh <GPU_IDX> carrybox_full sugar-fusion-carrybox -- bash scripts/server/run_full_carrybox.sh
#
# Optional overrides:
#   EXP_NAME=sm_v3_palmgrasp_lafan_full RL_ITERS=5001 NUM_ENVS=4096 ROLLOUT_ENVS=2048 IL_EPOCHS=1001
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_DIR}"

TASK_NAME="${TASK_NAME:-CarryBox}"
EXP_NAME="${EXP_NAME:-sm_v3_palmgrasp_lafan_full}"
RL_ITERS="${RL_ITERS:-5001}"
NUM_ENVS="${NUM_ENVS:-4096}"
ROLLOUT_ENVS="${ROLLOUT_ENVS:-2048}"
IL_EPOCHS="${IL_EPOCHS:-1001}"

export MOTION_DIR="${MOTION_DIR:-data/OmniCarryBox}"
echo "[Full Run] TASK=${TASK_NAME} EXP=${EXP_NAME} MOTION=${MOTION_DIR} ITERS=${RL_ITERS} ENVS=${NUM_ENVS} ROLLOUT=${ROLLOUT_ENVS} IL_EPOCHS=${IL_EPOCHS}"

bash train_fusion.sh "${TASK_NAME}" "${EXP_NAME}" "${RL_ITERS}" "${NUM_ENVS}" "${ROLLOUT_ENVS}" "${IL_EPOCHS}"
