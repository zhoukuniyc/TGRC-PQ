#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-python3}
DATA_ROOT=${DATA_ROOT:-data/lightcmr_bench}
OUT_DIR=${OUT_DIR:-runs/faiss_baseline}
SAVE_MODEL_DIR=${SAVE_MODEL_DIR:-faiss_models}
TASKS=${TASKS:-"f30k coco open"}
MS=${MS:-"2 4 8"}
KS_LIST=${KS_LIST:-"256"}
INDEX_TYPES=${INDEX_TYPES:-"pq"}
GPUS=${GPUS:-"0,1"}
USE_GPU_FAISS=${USE_GPU_FAISS:-0}
TRAIN_LIMIT=${TRAIN_LIMIT:-}
SKIP_EXISTING=${SKIP_EXISTING:-1}

IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
if [[ "${#GPU_ARRAY[@]}" -eq 0 ]]; then
  echo "No GPUs configured. Set GPUS, e.g. GPUS=0,1"
  exit 1
fi

declare -a JOBS=()
for task in $TASKS; do
  for m in $MS; do
    for ks in $KS_LIST; do
      for index_type in $INDEX_TYPES; do
        JOBS+=("$task $m $ks $index_type")
      done
    done
  done
done

echo "Faiss model scheduling on GPUs: ${GPU_ARRAY[*]}"
echo "Total requested jobs: ${#JOBS[@]}"

active=0
launched=0
for idx in "${!JOBS[@]}"; do
  read -r task m ks index_type <<< "${JOBS[$idx]}"
  gpu="${GPU_ARRAY[$((idx % ${#GPU_ARRAY[@]}))]}"
  tag="${index_type}"
  model_path="${SAVE_MODEL_DIR}/${task}/faiss_${tag}_M${m}_Ks${ks}.json"

  if [[ "$SKIP_EXISTING" == "1" && "$index_type" != "pq" && -e "$model_path" ]]; then
    echo "[SKIP] existing faiss ${index_type} meta ${model_path}"
    continue
  fi
  if [[ "$SKIP_EXISTING" == "1" && "$index_type" == "pq" && -e "${SAVE_MODEL_DIR}/${task}/pq_M${m}_Ks${ks}.pt" ]]; then
    echo "[SKIP] existing faiss init ${model_path}"
    continue
  fi

  faiss_args=()
  if [[ "$USE_GPU_FAISS" == "1" ]]; then
    faiss_args+=(--use-gpu-faiss --faiss-gpu-id 0)
  fi
  if [[ -n "$TRAIN_LIMIT" ]]; then
    faiss_args+=(--train-limit "$TRAIN_LIMIT")
  fi

  echo "[LAUNCH] faiss index_type=$index_type task=$task M=$m Ks=$ks gpu=$gpu"
  (
    CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" scripts/run_faiss_baseline.py \
      --data-root "$DATA_ROOT" \
      --task "$task" \
      --M "$m" \
      --Ks "$ks" \
      --index-type "$index_type" \
      --output-dir "$OUT_DIR" \
      --save-model-dir "$SAVE_MODEL_DIR" \
      "${faiss_args[@]}"
  ) &

  ((launched+=1))
  ((active+=1))
  if [[ "$active" -ge "${#GPU_ARRAY[@]}" ]]; then
    wait -n
    ((active-=1))
  fi
done

wait
echo "All requested Faiss model jobs completed. Launched: ${launched}"
