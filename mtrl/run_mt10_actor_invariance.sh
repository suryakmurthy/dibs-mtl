#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

dry_run=false
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --dry-run) dry_run=true ;;
        --help)
            echo 'Usage: bash run_mt10_actor_invariance.sh [--dry-run] [SEED]'
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
seed=${1:-1}
if [[ $# -gt 1 || ! "$seed" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo 'Expected one nonnegative integer seed.' >&2
    exit 2
fi

task_id=${MT10_TRANSFORM_TASK:-8}
if [[ ! "$task_id" =~ ^[0-9]$ ]]; then
    echo 'MT10_TRANSFORM_TASK must be a task ID from 0 through 9.' >&2
    exit 2
fi
run_root=${MT10_RUN_ROOT:-"$PWD/logs/actor-invariance-legacy-$(date +%Y%m%d-%H%M%S)"}
if [[ "$run_root" != /* ]]; then
    run_root="$PWD/$run_root"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Match the older full-run launchers. MT10 collects ten transitions per vector step.
common=(
    setup=metaworld env=metaworld-mt10 setup.device=cuda:0
    experiment.num_train_steps=2000000 experiment.init_steps=1500
    experiment.eval_freq=10000 experiment.num_eval_episodes=1
    experiment.transform_flag=False replay_buffer.batch_size=1280
    agent.multitask.num_envs=10 agent.multitask.should_use_disentangled_alpha=False
    agent.multitask.should_use_task_encoder=False
    agent.multitask.actor_cfg.should_condition_encoder_on_task_info=False
    agent.multitask.actor_cfg.should_concatenate_task_info_with_encoder=False
    agent.encoder.type_to_select=identity
)

run_method() {
    local method=$1 method_setting=$2
    local run_id="mt10-actor-legacy-${method}-cubic-task-${task_id}-seed-${seed}"
    local run_dir="$run_root/$run_id"
    local command=(
        python -u main.py "${common[@]}"
        "agent=${method}_state_sac" "$method_setting"
        "setup.seed=$seed" setup.debug.should_enable=True "setup.id=$run_id"
        "setup.save_dir=$run_dir" "hydra.run.dir=$run_dir/hydra"
        "agent.builder.actor_objective_transform_task=$task_id"
    )
    if "$dry_run"; then
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_VISIBLE_DEVICES"
        printf '%q ' "${command[@]}"
        printf '\n'
        return
    fi
    mkdir -p "$run_root"
    mkdir "$run_dir"
    "${command[@]}" 2>&1 | tee "$run_dir/console.log"
}

run_method dibs agent.builder.radius=0.025
run_method nashmtl agent.builder.update_weights_every=100
