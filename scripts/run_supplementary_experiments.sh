#!/usr/bin/env bash
set -euo pipefail

# Runs the additional COCO/PQ/M=4 experiments used for the supplementary
# component-ablation and hyperparameter-sensitivity tables.
#
# Unlike run_locked_main_table.sh, this script builds one global queue across
# all supplementary-experiment variants, seeds, and selected tasks. This keeps both GPUs
# busy instead of running one 3-seed variant at a time.

PY=${PY:-python3}
TASKS=${TASKS:-coco}
MS=${MS:-4}
KS_LIST=${KS_LIST:-256}
BASELINE_TYPES=${BASELINE_TYPES:-pq}
SEEDS=${SEEDS:-"1 2 3"}

DATA_ROOT=${DATA_ROOT:-data/lightcmr_bench}
FAISS_OUT_DIR=${FAISS_OUT_DIR:-runs/faiss_baseline}
FAISS_MODEL_DIR=${FAISS_MODEL_DIR:-faiss_models}
OUT_ROOT=${OUT_ROOT:-runs/supplementary_experiments}

GPUS=${GPUS:-"0,1"}
JOBS_PER_GPU=${JOBS_PER_GPU:-4}
SCHEDULER_MODE=${SCHEDULER_MODE:-auto}
SCHED_POLL_SEC=${SCHED_POLL_SEC:-5}
LAUNCH_STAGGER_SEC=${LAUNCH_STAGGER_SEC:-1}
GPU_FREE_MEM_RESERVE_MB=${GPU_FREE_MEM_RESERVE_MB:-2048}
JOB_MEM_OVERRIDE_MB=${JOB_MEM_OVERRIDE_MB:-0}
STATUS_PRINT_SEC=${STATUS_PRINT_SEC:-30}
RUN_FAISS_FIRST=${RUN_FAISS_FIRST:-0}
SKIP_EXISTING_FAISS=${SKIP_EXISTING_FAISS:-1}
SKIP_EXISTING_CALIB=${SKIP_EXISTING_CALIB:-1}
USE_GPU_FAISS=${USE_GPU_FAISS:-0}

# Locked recipe used by the current 3-seed main table.
HIDDEN_DIM=${HIDDEN_DIM:-512}
RETRIEVAL_DIM=${RETRIEVAL_DIM:-64}
LIFT_HIDDEN_DIM=${LIFT_HIDDEN_DIM:-256}
LR=${LR:-2e-4}
BATCH_SIZE=${BATCH_SIZE:-1024}
EPOCHS=${EPOCHS:-80}
PATIENCE=${PATIENCE:-10}
REC_WEIGHT_DEFAULT=${REC_WEIGHT_DEFAULT:-1.0}
CROSS_REC_WEIGHT_DEFAULT=${CROSS_REC_WEIGHT_DEFAULT:-1.0}
QCL_WEIGHT_DEFAULT=${QCL_WEIGHT_DEFAULT:-0.10}
CL_WEIGHT_DEFAULT=${CL_WEIGHT_DEFAULT:-0.01}
TEACHER_RANK_WEIGHT_DEFAULT=${TEACHER_RANK_WEIGHT_DEFAULT:-0.10}
TEACHER_TOPK_DEFAULT=${TEACHER_TOPK_DEFAULT:-16}
GLOBAL_TEACHER_RANK_WEIGHT=${GLOBAL_TEACHER_RANK_WEIGHT:-0.0}
GLOBAL_TEACHER_TOPK=${GLOBAL_TEACHER_TOPK:-0}
TEACHER_TEMPERATURE=${TEACHER_TEMPERATURE:-0.04}
GATED_CALIBRATOR=${GATED_CALIBRATOR:-0}

RUN_COMPONENT=${RUN_COMPONENT:-1}
RUN_SENSITIVITY=${RUN_SENSITIVITY:-1}
RUN_EXTENDED_SENSITIVITY=${RUN_EXTENDED_SENSITIVITY:-0}
DRY_RUN=${DRY_RUN:-0}
COLLECT_AFTER=${COLLECT_AFTER:-1}
LOCK_DIR="${OUT_ROOT}/.run_supplementary_experiments.lock"

acquire_lock() {
  mkdir -p "$OUT_ROOT"
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "$$" > "${LOCK_DIR}/pid"
    return
  fi

  if [[ -f "${LOCK_DIR}/pid" ]]; then
    local existing_pid
    existing_pid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      echo "[LOCK] another run_supplementary_experiments.sh is already running with pid=${existing_pid}"
      exit 1
    fi
  fi

  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR"
  echo "$$" > "${LOCK_DIR}/pid"
}

release_lock() {
  rm -rf "$LOCK_DIR"
}

IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
if [[ "${#GPU_ARRAY[@]}" -eq 0 ]]; then
  echo "No GPUs configured. Set GPUS, e.g. GPUS=0,1"
  exit 1
fi

if [[ "$JOBS_PER_GPU" -le 0 ]]; then
  echo "JOBS_PER_GPU must be >= 1"
  exit 1
fi

declare -A PID_TO_GPU=()
declare -A ACTIVE_PER_GPU=()
for gpu in "${GPU_ARRAY[@]}"; do
  ACTIVE_PER_GPU["$gpu"]=0
done
LAST_STATUS_TS=0
SELECTED_GPU=""

estimate_job_mem_mb() {
  if [[ "$JOB_MEM_OVERRIDE_MB" -gt 0 ]]; then
    echo "$JOB_MEM_OVERRIDE_MB"
    return
  fi

  local baseline_type=$1
  local task=$2
  local estimate=2200

  case "$baseline_type" in
    pq) estimate=$((estimate + 200)) ;;
    opq) estimate=$((estimate + 350)) ;;
    rq) estimate=$((estimate + 700)) ;;
  esac

  if [[ "$BATCH_SIZE" -gt 1024 ]]; then
    estimate=$((estimate + ((BATCH_SIZE - 1024) * 900 / 1024)))
  fi
  if [[ "$HIDDEN_DIM" -gt 512 ]]; then
    estimate=$((estimate + ((HIDDEN_DIM - 512) * 350 / 512)))
  fi
  if [[ "$RETRIEVAL_DIM" -gt 64 ]]; then
    estimate=$((estimate + ((RETRIEVAL_DIM - 64) * 500 / 64)))
  fi
  if [[ "$GLOBAL_TEACHER_TOPK" -gt 0 ]]; then
    estimate=$((estimate + 1200 + GLOBAL_TEACHER_TOPK * 25))
  fi
  if [[ "$GATED_CALIBRATOR" == "1" ]]; then
    estimate=$((estimate + 200))
  fi
  if [[ "$task" == "open" ]]; then
    estimate=$((estimate + 300))
  fi

  estimate=$((estimate + 1200))
  echo "$estimate"
}

get_gpu_free_mem_mb() {
  local target_gpu=$1
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F',' -v gpu="$target_gpu" '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($1 == gpu) print $2}'
}

print_scheduler_status() {
  local now
  now="$(date +%s)"
  if [[ "$LAST_STATUS_TS" -ne 0 ]] && [[ $((now - LAST_STATUS_TS)) -lt "$STATUS_PRINT_SEC" ]]; then
    return
  fi
  LAST_STATUS_TS="$now"

  local parts=()
  for gpu in "${GPU_ARRAY[@]}"; do
    local active="${ACTIVE_PER_GPU[$gpu]:-0}"
    local free_mb
    free_mb="$(get_gpu_free_mem_mb "$gpu")"
    if [[ -z "$free_mb" ]]; then
      free_mb="NA"
    fi
    parts+=("gpu${gpu}:jobs=${active},free=${free_mb}MB")
  done
  echo "[STATUS] ${parts[*]}" >&2
}

refresh_active_jobs() {
  local running_pids
  running_pids="$(jobs -pr || true)"

  for pid in "${!PID_TO_GPU[@]}"; do
    if ! grep -qw "$pid" <<<"$running_pids"; then
      local gpu="${PID_TO_GPU[$pid]}"
      if wait "$pid"; then
        :
      else
        local status=$?
        echo "[ERROR] job pid=${pid} gpu=${gpu} exited with status ${status}"
        exit "$status"
      fi
      ACTIVE_PER_GPU["$gpu"]=$((ACTIVE_PER_GPU["$gpu"] - 1))
      unset PID_TO_GPU["$pid"]
    fi
  done
}

select_gpu_for_job() {
  local baseline_type=$1
  local task=$2
  local required_mb=$3
  SELECTED_GPU=""

  while true; do
    refresh_active_jobs

    local best_gpu=""
    local best_free=-1
    local slot_blocked=0
    local mem_blocked=0

    for gpu in "${GPU_ARRAY[@]}"; do
      local active_on_gpu="${ACTIVE_PER_GPU[$gpu]:-0}"
      if [[ "$active_on_gpu" -ge "$JOBS_PER_GPU" ]]; then
        slot_blocked=1
        continue
      fi

      local free_mb
      free_mb="$(get_gpu_free_mem_mb "$gpu")"
      if [[ -z "$free_mb" ]]; then
        continue
      fi

      if [[ "$SCHEDULER_MODE" == "fixed" ]]; then
        best_gpu="$gpu"
        break
      fi

      if [[ "$free_mb" -ge $((required_mb + GPU_FREE_MEM_RESERVE_MB)) ]]; then
        if [[ "$free_mb" -gt "$best_free" ]]; then
          best_free="$free_mb"
          best_gpu="$gpu"
        fi
      else
        mem_blocked=1
      fi
    done

    if [[ -n "$best_gpu" ]]; then
      SELECTED_GPU="$best_gpu"
      return
    fi

    print_scheduler_status
    if [[ "$slot_blocked" == "1" && "$mem_blocked" == "0" ]]; then
      echo "[WAIT] all eligible GPUs are at JOBS_PER_GPU=${JOBS_PER_GPU}; polling again in ${SCHED_POLL_SEC}s" >&2
    else
      echo "[WAIT] no GPU satisfies required=${required_mb}MB reserve=${GPU_FREE_MEM_RESERVE_MB}MB jobs_per_gpu=${JOBS_PER_GPU}; polling again in ${SCHED_POLL_SEC}s" >&2
    fi
    sleep "$SCHED_POLL_SEC"
  done
}

result_stem() {
  local task=$1
  local baseline_type=$2
  if [[ "$baseline_type" == "pq" ]]; then
    echo "${task}_decoder_calibrator"
  else
    echo "${task}_${baseline_type}_decoder_calibrator"
  fi
}

job_output_dir() {
  local group=$1
  local variant=$2
  local baseline_type=$3
  local seed=$4
  local task=$5
  local m=$6
  local ks=$7
  echo "${OUT_ROOT}/${group}/calibrated/${variant}/${baseline_type}/seed_${seed}/${task}_${baseline_type}_M${m}_Ks${ks}"
}

result_jsonl_path() {
  local group=$1
  local variant=$2
  local baseline_type=$3
  local seed=$4
  local task=$5
  local m=$6
  local ks=$7
  local stem
  stem="$(result_stem "$task" "$baseline_type")"
  echo "$(job_output_dir "$group" "$variant" "$baseline_type" "$seed" "$task" "$m" "$ks")/logs/${stem}.jsonl"
}

collect_variant_summary() {
  local group=$1
  local variant=$2
  local baseline_type=$3
  local seed=$4
  local calib_dir="${OUT_ROOT}/${group}/calibrated/${variant}/${baseline_type}/seed_${seed}"
  local summary_dir="${OUT_ROOT}/${group}/summary/${variant}/${baseline_type}/seed_${seed}"

  "$PY" scripts/collect_locked_main_table.py \
    --faiss-dir "$FAISS_OUT_DIR" \
    --calibrated-dir "$calib_dir" \
    --output-dir "$summary_dir" \
    --baseline-type "$baseline_type" \
    --tasks $TASKS \
    --ms $MS \
    --ks $KS_LIST
}

declare -a VARIANTS=()
add_variant() {
  local group=$1
  local variant=$2
  local rec_weight=$3
  local cross_rec_weight=$4
  local qcl_weight=$5
  local cl_weight=$6
  local teacher_rank_weight=$7
  local teacher_topk=$8
  VARIANTS+=("${group}|${variant}|${rec_weight}|${cross_rec_weight}|${qcl_weight}|${cl_weight}|${teacher_rank_weight}|${teacher_topk}")
}

if [[ "$RUN_COMPONENT" == "1" ]]; then
  add_variant component_ablation rec_only 1.0 0.0 0.0 0.0 0.0 0
  add_variant component_ablation rec_cross 1.0 1.0 0.0 0.0 0.0 0
  add_variant component_ablation rec_cross_qcl 1.0 1.0 "$QCL_WEIGHT_DEFAULT" 0.0 0.0 0
  add_variant component_ablation rec_cross_qcl_cl 1.0 1.0 "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" 0.0 0
fi

if [[ "$RUN_SENSITIVITY" == "1" ]]; then
  add_variant hyperparam_sensitivity qcl_005 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" 0.05 "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity qcl_020 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" 0.20 "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity teacher_rank_005 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" 0.05 "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity teacher_rank_020 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" 0.20 "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity teacher_topk_8 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" 8
  add_variant hyperparam_sensitivity teacher_topk_32 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" 32
fi

if [[ "$RUN_EXTENDED_SENSITIVITY" == "1" ]]; then
  add_variant hyperparam_sensitivity qcl_001 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" 0.01 "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity qcl_002 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" 0.02 "$CL_WEIGHT_DEFAULT" "$TEACHER_RANK_WEIGHT_DEFAULT" "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity teacher_rank_030 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" 0.30 "$TEACHER_TOPK_DEFAULT"
  add_variant hyperparam_sensitivity teacher_rank_040 "$REC_WEIGHT_DEFAULT" "$CROSS_REC_WEIGHT_DEFAULT" "$QCL_WEIGHT_DEFAULT" "$CL_WEIGHT_DEFAULT" 0.40 "$TEACHER_TOPK_DEFAULT"
fi

declare -a JOBS=()
for variant_spec in "${VARIANTS[@]}"; do
  IFS='|' read -r group variant rec_weight cross_rec_weight qcl_weight cl_weight teacher_rank_weight teacher_topk <<< "$variant_spec"
  for baseline_type in $BASELINE_TYPES; do
    for seed in $SEEDS; do
      for task in $TASKS; do
        for m in $MS; do
          for ks in $KS_LIST; do
            JOBS+=("${group}|${variant}|${rec_weight}|${cross_rec_weight}|${qcl_weight}|${cl_weight}|${teacher_rank_weight}|${teacher_topk}|${baseline_type}|${seed}|${task}|${m}|${ks}")
          done
        done
      done
    done
  done
done

acquire_lock
trap release_lock EXIT

echo "Supplementary experiment global queue"
echo "Variants: ${#VARIANTS[@]}"
echo "Baseline types: ${BASELINE_TYPES}"
echo "Seeds: ${SEEDS}"
echo "Tasks: ${TASKS}"
echo "M values: ${MS}"
echo "Ks values: ${KS_LIST}"
echo "GPUs: ${GPU_ARRAY[*]}"
echo "Concurrent jobs per GPU: ${JOBS_PER_GPU}"
echo "GPU free-memory reserve (MB): ${GPU_FREE_MEM_RESERVE_MB}"
echo "Total queued jobs: ${#JOBS[@]}"

if [[ "$RUN_FAISS_FIRST" == "1" ]]; then
  echo "[STAGE 1] building required Faiss models"
  PY="$PY" \
  DATA_ROOT="$DATA_ROOT" \
  OUT_DIR="$FAISS_OUT_DIR" \
  SAVE_MODEL_DIR="$FAISS_MODEL_DIR" \
  TASKS="$TASKS" \
  MS="$MS" \
  KS_LIST="$KS_LIST" \
  INDEX_TYPES="$BASELINE_TYPES" \
  GPUS="$GPUS" \
  USE_GPU_FAISS="$USE_GPU_FAISS" \
  SKIP_EXISTING="$SKIP_EXISTING_FAISS" \
  bash scripts/build_faiss_models.sh
fi

total_completed=0
total_pending=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r group variant rec_weight cross_rec_weight qcl_weight cl_weight teacher_rank_weight teacher_topk baseline_type seed task m ks <<< "$job"
  result_jsonl="$(result_jsonl_path "$group" "$variant" "$baseline_type" "$seed" "$task" "$m" "$ks")"
  if [[ -e "$result_jsonl" ]]; then
    ((total_completed+=1))
  else
    ((total_pending+=1))
  fi
done
echo "[PLAN] total_jobs=${#JOBS[@]} completed=${total_completed} pending=${total_pending}"

echo "[STAGE 2] running global supplementary-experiment job queue"
total_launched=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r group variant rec_weight cross_rec_weight qcl_weight cl_weight teacher_rank_weight teacher_topk baseline_type seed task m ks <<< "$job"
  faiss_meta="${FAISS_MODEL_DIR}/${task}/faiss_${baseline_type}_M${m}_Ks${ks}.json"
  result_jsonl="$(result_jsonl_path "$group" "$variant" "$baseline_type" "$seed" "$task" "$m" "$ks")"
  out_dir="$(job_output_dir "$group" "$variant" "$baseline_type" "$seed" "$task" "$m" "$ks")"

  if [[ ! -e "$faiss_meta" ]]; then
    echo "[ERROR] missing faiss meta ${faiss_meta}"
    exit 1
  fi
  if [[ "$SKIP_EXISTING_CALIB" == "1" && -e "$result_jsonl" ]]; then
    echo "[SKIP] existing result group=${group} variant=${variant} baseline=${baseline_type} seed=${seed} task=${task} M=${m} Ks=${ks}"
    continue
  fi

  required_mb="$(estimate_job_mem_mb "$baseline_type" "$task")"
  select_gpu_for_job "$baseline_type" "$task" "$required_mb"
  gpu="$SELECTED_GPU"
  echo "[LAUNCH] group=${group} variant=${variant} task=${task} M=${m} Ks=${ks} baseline=${baseline_type} seed=${seed} gpu=${gpu}"

  cmd=(
    "$PY" scripts/train_decoder_calibrator.py
    --data-root "$DATA_ROOT"
    --task "$task"
    --M "$m"
    --Ks "$ks"
    --pq-init-dir "$FAISS_MODEL_DIR"
    --baseline-type "$baseline_type"
    --output-dir "$out_dir"
    --hidden-dim "$HIDDEN_DIM"
    --retrieval-dim "$RETRIEVAL_DIM"
    --lift-hidden-dim "$LIFT_HIDDEN_DIM"
    --lr "$LR"
    --batch-size "$BATCH_SIZE"
    --epochs "$EPOCHS"
    --patience "$PATIENCE"
    --seed "$seed"
    --rec-weight "$rec_weight"
    --cross-rec-weight "$cross_rec_weight"
    --qcl-weight "$qcl_weight"
    --cl-weight "$cl_weight"
    --teacher-rank-weight "$teacher_rank_weight"
    --teacher-topk "$teacher_topk"
    --global-teacher-rank-weight "$GLOBAL_TEACHER_RANK_WEIGHT"
    --global-teacher-topk "$GLOBAL_TEACHER_TOPK"
    --teacher-temperature "$TEACHER_TEMPERATURE"
  )
  if [[ "$GATED_CALIBRATOR" == "1" ]]; then
    cmd+=(--gated-calibrator)
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY-RUN] CUDA_VISIBLE_DEVICES=%q' "$gpu"
    printf ' %q' "${cmd[@]}"
    printf '\n'
  else
    (
      CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}"
    ) &
    pid=$!
    PID_TO_GPU["$pid"]="$gpu"
    ACTIVE_PER_GPU["$gpu"]=$((ACTIVE_PER_GPU["$gpu"] + 1))
    print_scheduler_status
  fi

  ((total_launched+=1))
  if [[ "$DRY_RUN" != "1" && "$SCHEDULER_MODE" == "auto" ]]; then
    sleep "$LAUNCH_STAGGER_SEC"
  fi
done

while [[ "$DRY_RUN" != "1" && "${#PID_TO_GPU[@]}" -gt 0 ]]; do
  refresh_active_jobs
  print_scheduler_status
  if [[ "${#PID_TO_GPU[@]}" -gt 0 ]]; then
    sleep "$SCHED_POLL_SEC"
  fi
done

echo "[STAGE 3] collecting variant summaries"
if [[ "$DRY_RUN" == "1" ]]; then
  echo "[DRY-RUN] skipped summary collection"
elif [[ "$COLLECT_AFTER" == "1" ]]; then
  for variant_spec in "${VARIANTS[@]}"; do
    IFS='|' read -r group variant rec_weight cross_rec_weight qcl_weight cl_weight teacher_rank_weight teacher_topk <<< "$variant_spec"
    for baseline_type in $BASELINE_TYPES; do
      for seed in $SEEDS; do
        collect_variant_summary "$group" "$variant" "$baseline_type" "$seed"
      done
    done
  done
  collect_cmd=(
    "$PY" scripts/collect_supplementary_experiments.py
    --experiment-root "$OUT_ROOT"
    --locked-summary-root runs/locked_main_table/summary
    --faiss-baseline-dir "$FAISS_OUT_DIR"
    --output-dir "${OUT_ROOT}/summary"
    --task coco
    --baseline-type pq
    --M 4
    --Ks 256
    --seeds
  )
  for seed in $SEEDS; do
    collect_cmd+=("$seed")
  done
  if [[ "$RUN_EXTENDED_SENSITIVITY" == "1" ]]; then
    collect_cmd+=(--include-extended-sensitivity)
  fi
  "${collect_cmd[@]}"
fi

echo
echo "[DONE] supplementary experiment global queue completed. Total launched calibrated jobs: ${total_launched}"
echo "Summary tables:"
echo "  ${OUT_ROOT}/summary/component_ablation.csv"
echo "  ${OUT_ROOT}/summary/hyperparameter_sensitivity.csv"
