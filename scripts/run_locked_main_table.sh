#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python3}
DATA_ROOT=${DATA_ROOT:-data/lightcmr_bench}
FAISS_OUT_DIR=${FAISS_OUT_DIR:-runs/faiss_baseline}
FAISS_MODEL_DIR=${FAISS_MODEL_DIR:-faiss_models}
CALIB_OUT_ROOT=${CALIB_OUT_ROOT:-runs/locked_main_table/calibrated}
SUMMARY_OUT_DIR=${SUMMARY_OUT_DIR:-runs/locked_main_table/summary}
LOCK_ROOT=${LOCK_ROOT:-runs/locked_main_table}
TASKS=${TASKS:-"f30k coco open"}
MS=${MS:-"2 4 8"}
KS_LIST=${KS_LIST:-"256"}
BASELINE_TYPE=${BASELINE_TYPE:-rq}
BASELINE_TYPES=${BASELINE_TYPES:-$BASELINE_TYPE}
GPUS=${GPUS:-"0,1"}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
SCHEDULER_MODE=${SCHEDULER_MODE:-auto}
SCHED_POLL_SEC=${SCHED_POLL_SEC:-5}
LAUNCH_STAGGER_SEC=${LAUNCH_STAGGER_SEC:-2}
GPU_FREE_MEM_RESERVE_MB=${GPU_FREE_MEM_RESERVE_MB:-2048}
JOB_MEM_OVERRIDE_MB=${JOB_MEM_OVERRIDE_MB:-0}
STATUS_PRINT_SEC=${STATUS_PRINT_SEC:-30}
RUN_FAISS_FIRST=${RUN_FAISS_FIRST:-1}
SKIP_EXISTING_FAISS=${SKIP_EXISTING_FAISS:-1}
SKIP_EXISTING_CALIB=${SKIP_EXISTING_CALIB:-1}
USE_GPU_FAISS=${USE_GPU_FAISS:-0}

# Locked recipe after f30k confirmation.
HIDDEN_DIM=${HIDDEN_DIM:-512}
RETRIEVAL_DIM=${RETRIEVAL_DIM:-64}
LIFT_HIDDEN_DIM=${LIFT_HIDDEN_DIM:-256}
LR=${LR:-2e-4}
BATCH_SIZE=${BATCH_SIZE:-1024}
EPOCHS=${EPOCHS:-80}
PATIENCE=${PATIENCE:-10}
SEED=${SEED:-1}
SEEDS=${SEEDS:-$SEED}
REC_WEIGHT=${REC_WEIGHT:-1.0}
CROSS_REC_WEIGHT=${CROSS_REC_WEIGHT:-1.0}
QCL_WEIGHT=${QCL_WEIGHT:-0.10}
CL_WEIGHT=${CL_WEIGHT:-0.01}
TEACHER_RANK_WEIGHT=${TEACHER_RANK_WEIGHT:-0.10}
TEACHER_TOPK=${TEACHER_TOPK:-16}
GLOBAL_TEACHER_RANK_WEIGHT=${GLOBAL_TEACHER_RANK_WEIGHT:-0.0}
GLOBAL_TEACHER_TOPK=${GLOBAL_TEACHER_TOPK:-0}
TEACHER_TEMPERATURE=${TEACHER_TEMPERATURE:-0.04}
GATED_CALIBRATOR=${GATED_CALIBRATOR:-0}
LOCK_DIR="${LOCK_ROOT}/.run_locked_main_table.lock"

acquire_lock() {
  mkdir -p "$LOCK_ROOT"
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "$$" > "${LOCK_DIR}/pid"
    return
  fi

  if [[ -f "${LOCK_DIR}/pid" ]]; then
    local existing_pid
    existing_pid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      echo "[LOCK] another run_locked_main_table.sh is already running with pid=${existing_pid}"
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

acquire_lock
trap release_lock EXIT

IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
if [[ "${#GPU_ARRAY[@]}" -eq 0 ]]; then
  echo "No GPUs configured. Set GPUS, e.g. GPUS=0,1"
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

  # Safety margin for dataloader / fragmentation.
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
      echo "[WAIT] all eligible GPUs are at JOBS_PER_GPU=${JOBS_PER_GPU}; baseline=${baseline_type} task=${task}; polling again in ${SCHED_POLL_SEC}s" >&2
    else
      echo "[WAIT] no GPU currently satisfies baseline=${baseline_type} task=${task} required=${required_mb}MB reserve=${GPU_FREE_MEM_RESERVE_MB}MB jobs_per_gpu=${JOBS_PER_GPU}; polling again in ${SCHED_POLL_SEC}s" >&2
    fi
    sleep "$SCHED_POLL_SEC"
  done
}

result_jsonl_path() {
  local calib_root=$1
  local baseline_type=$2
  local seed=$3
  local task=$4
  local m=$5
  local ks=$6

  if [[ "$baseline_type" == "pq" ]]; then
    echo "${calib_root}/${baseline_type}/seed_${seed}/${task}_${baseline_type}_M${m}_Ks${ks}/logs/${task}_decoder_calibrator.jsonl"
  else
    echo "${calib_root}/${baseline_type}/seed_${seed}/${task}_${baseline_type}_M${m}_Ks${ks}/logs/${task}_${baseline_type}_decoder_calibrator.jsonl"
  fi
}

job_output_dir() {
  local calib_root=$1
  local baseline_type=$2
  local seed=$3
  local task=$4
  local m=$5
  local ks=$6
  echo "${calib_root}/${baseline_type}/seed_${seed}/${task}_${baseline_type}_M${m}_Ks${ks}"
}

declare -a JOBS=()
for baseline_type in $BASELINE_TYPES; do
  for seed in $SEEDS; do
    for task in $TASKS; do
      for m in $MS; do
        for ks in $KS_LIST; do
          JOBS+=("$baseline_type $seed $task $m $ks")
        done
      done
    done
  done
done

echo "Locked main-table batch"
echo "Baseline types: ${BASELINE_TYPES}"
echo "Seeds: ${SEEDS}"
echo "Task-level scheduling on GPUs: ${GPU_ARRAY[*]}"
echo "Scheduler mode: ${SCHEDULER_MODE}"
echo "Concurrent jobs per GPU: ${JOBS_PER_GPU}"
echo "GPU free-memory reserve (MB): ${GPU_FREE_MEM_RESERVE_MB}"
echo "Total queued jobs: ${#JOBS[@]}"

total_launched=0
total_completed=0
total_pending=0
if [[ "$JOBS_PER_GPU" -le 0 ]]; then
  echo "JOBS_PER_GPU must be >= 1"
  exit 1
fi

for idx in "${!JOBS[@]}"; do
  read -r CURRENT_BASELINE_TYPE CURRENT_SEED task m ks <<< "${JOBS[$idx]}"
  calib_jsonl="$(result_jsonl_path "$CALIB_OUT_ROOT" "$CURRENT_BASELINE_TYPE" "$CURRENT_SEED" "$task" "$m" "$ks")"
  if [[ -e "$calib_jsonl" ]]; then
    ((total_completed+=1))
  else
    ((total_pending+=1))
  fi
done
echo "[PLAN] total_jobs=${#JOBS[@]} completed=${total_completed} pending=${total_pending}"

if [[ "$RUN_FAISS_FIRST" == "1" ]]; then
  echo "[STAGE 1] building required Faiss models for baseline_types=${BASELINE_TYPES}"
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

echo "[STAGE 2] running global mixed job queue"
for idx in "${!JOBS[@]}"; do
  read -r CURRENT_BASELINE_TYPE CURRENT_SEED task m ks <<< "${JOBS[$idx]}"
  faiss_meta="${FAISS_MODEL_DIR}/${task}/faiss_${CURRENT_BASELINE_TYPE}_M${m}_Ks${ks}.json"
  calib_jsonl="$(result_jsonl_path "$CALIB_OUT_ROOT" "$CURRENT_BASELINE_TYPE" "$CURRENT_SEED" "$task" "$m" "$ks")"
  out_dir="$(job_output_dir "$CALIB_OUT_ROOT" "$CURRENT_BASELINE_TYPE" "$CURRENT_SEED" "$task" "$m" "$ks")"

  if [[ ! -e "$faiss_meta" ]]; then
    echo "[ERROR] missing faiss meta ${faiss_meta}"
    exit 1
  fi
  if [[ "$SKIP_EXISTING_CALIB" == "1" && -e "$calib_jsonl" ]]; then
    echo "[SKIP] existing calibrated result ${calib_jsonl}"
    continue
  fi

  required_mb="$(estimate_job_mem_mb "$CURRENT_BASELINE_TYPE" "$task")"
  select_gpu_for_job "$CURRENT_BASELINE_TYPE" "$task" "$required_mb"
  gpu="$SELECTED_GPU"
  echo "[LAUNCH] calibrate task=$task M=$m Ks=$ks baseline=$CURRENT_BASELINE_TYPE seed=$CURRENT_SEED gpu=$gpu"
  (
    cmd=(
      "$PY" scripts/train_decoder_calibrator.py
      --data-root "$DATA_ROOT"
      --task "$task"
      --M "$m"
      --Ks "$ks"
      --pq-init-dir "$FAISS_MODEL_DIR"
      --baseline-type "$CURRENT_BASELINE_TYPE"
      --output-dir "$out_dir"
      --hidden-dim "$HIDDEN_DIM"
      --retrieval-dim "$RETRIEVAL_DIM"
      --lift-hidden-dim "$LIFT_HIDDEN_DIM"
      --lr "$LR"
      --batch-size "$BATCH_SIZE"
      --epochs "$EPOCHS"
      --patience "$PATIENCE"
      --seed "$CURRENT_SEED"
      --rec-weight "$REC_WEIGHT"
      --cross-rec-weight "$CROSS_REC_WEIGHT"
      --qcl-weight "$QCL_WEIGHT"
      --cl-weight "$CL_WEIGHT"
      --teacher-rank-weight "$TEACHER_RANK_WEIGHT"
      --teacher-topk "$TEACHER_TOPK"
      --global-teacher-rank-weight "$GLOBAL_TEACHER_RANK_WEIGHT"
      --global-teacher-topk "$GLOBAL_TEACHER_TOPK"
      --teacher-temperature "$TEACHER_TEMPERATURE"
    )
    if [[ "$GATED_CALIBRATOR" == "1" ]]; then
      cmd+=(--gated-calibrator)
    fi
    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}"
  ) &
  pid=$!
  PID_TO_GPU["$pid"]="$gpu"
  ACTIVE_PER_GPU["$gpu"]=$((ACTIVE_PER_GPU["$gpu"] + 1))
  print_scheduler_status

  ((total_launched+=1))
  if [[ "$SCHEDULER_MODE" == "auto" ]]; then
    sleep "$LAUNCH_STAGGER_SEC"
  fi
done

while [[ "${#PID_TO_GPU[@]}" -gt 0 ]]; do
  refresh_active_jobs
  print_scheduler_status
  if [[ "${#PID_TO_GPU[@]}" -gt 0 ]]; then
    sleep "$SCHED_POLL_SEC"
  fi
done

echo "[STAGE 3] collecting locked main-table summaries"
for CURRENT_BASELINE_TYPE in $BASELINE_TYPES; do
  for CURRENT_SEED in $SEEDS; do
    CURRENT_CALIB_OUT_ROOT="${CALIB_OUT_ROOT}/${CURRENT_BASELINE_TYPE}/seed_${CURRENT_SEED}"
    CURRENT_SUMMARY_OUT_DIR="${SUMMARY_OUT_DIR}/${CURRENT_BASELINE_TYPE}/seed_${CURRENT_SEED}"
    "$PY" scripts/collect_locked_main_table.py \
      --faiss-dir "$FAISS_OUT_DIR" \
      --calibrated-dir "$CURRENT_CALIB_OUT_ROOT" \
      --output-dir "$CURRENT_SUMMARY_OUT_DIR" \
      --baseline-type "$CURRENT_BASELINE_TYPE" \
      --tasks $TASKS \
      --ms $MS \
      --ks $KS_LIST
  done
done

echo "Locked main-table pipeline completed. Total launched calibrated jobs: ${total_launched}"
