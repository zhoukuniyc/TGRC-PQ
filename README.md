# TGRC-PQ

This repository contains the source code and compact result summaries for
**Teacher-Guided Residual Calibration for Product-Quantized Cross-Modal Retrieval**.

TGRC-PQ builds on fixed Faiss PQ/OPQ/RQ gallery backbones and learns lightweight
residual calibrators for decoded quantized gallery features and original query
features.

## Repository Layout

```text
tgrc_pq/
  data.py                         # LightCMR-Bench feature loader
  metrics.py                      # asymmetric T2I/I2T recall evaluation
scripts/
  prepare_lightcmr_bench.py       # materialize the public feature dataset
  run_faiss_baseline.py           # train/evaluate PQ, OPQ, and RQ backbones
  train_decoder_calibrator.py     # main TGRC-PQ training script
  build_faiss_models.sh           # build required Faiss indexes
  run_locked_main_table.sh        # run the 3-seed PQ/OPQ/RQ main table
  aggregate_locked_main_table_stats.py
  compute_codeword_usage_metrics.py
  run_supplementary_experiments.sh
  collect_supplementary_experiments.py
  generate_qualitative_rank_evidence.py
configs/
  locked_tgrc_pq_main.json        # main-table recipe
  supplementary_experiments.json  # ablation and sensitivity settings
results/
  locked_main_table/summary/      # Table 2, Table 3, codeword usage summaries
  supplementary_experiments/summary/ # component ablation and sensitivity summaries
  faiss_baseline/                 # raw Faiss baseline logs
  qualitative_rank_evidence/      # selected qualitative examples metadata
faiss_models_metadata/            # metadata for saved Faiss indexes
```

## Large Artifacts

Large files are not committed here. The public artifact package is hosted on
Hugging Face:

```text
https://huggingface.co/datasets/zhoukun/LightCMR-Bench
```

The local sibling folder mirrors the Hugging Face artifact layout:

```text
../tgrc_pq_openreview_artifacts/
```

It contains the full feature dataset, saved Faiss indexes, TGRC-PQ checkpoints,
raw supplementary-experiment outputs, and full qualitative rank evidence. See
the Hugging Face dataset card or the artifact `README.md` for details.

The feature dataset is derived from the Flickr30K, COCO, and OpenImages portions
of Localized Narratives using BEiT3-Large feature extraction. Please cite the
original Localized Narratives dataset when using the released features:

```text
https://google.github.io/localized-narratives/
```

To use the artifact bundle from this source repository:

```bash
mkdir -p data
ln -s ../tgrc_pq_openreview_artifacts/data_lightcmr_bench data/lightcmr_bench
ln -s ../tgrc_pq_openreview_artifacts/faiss_models faiss_models
```

The feature data can also be downloaded directly from Hugging Face:

```bash
python3 scripts/prepare_lightcmr_bench.py \
  --dataset zhoukun/LightCMR-Bench \
  --output-root data/lightcmr_bench \
  --prefer-repo-files
```

## Citation

If you use this code, dataset, or artifact bundle, please cite the TGRC-PQ
paper:

```text
Zhou, Kun and HASSAN, FADRATUL HAFINAZ and Gan, Keng Hoon,
Attention-Guided Product Quantization for Efficient Cross-Modal Retrieval.
Available at SSRN: https://ssrn.com/abstract=6022619 or
http://dx.doi.org/10.2139/ssrn.6022619
```

```bibtex
@misc{zhou_attention_guided_pq_ssrn,
  title        = {Attention-Guided Product Quantization for Efficient Cross-Modal Retrieval},
  author       = {Zhou, Kun and Hassan, Fadratul Hafinaz and Gan, Keng Hoon},
  howpublished = {Available at SSRN: \url{https://ssrn.com/abstract=6022619}},
  doi          = {10.2139/ssrn.6022619}
}
```

## Environment

Create a Python environment with PyTorch, Faiss, and the small utility stack:

```bash
pip install -r requirements.txt
pip install faiss-cpu
```

For GPU Faiss, install a matching `faiss-gpu` package in a CUDA-compatible
environment.

## Reproduce One Setting

Build the fixed Faiss backbone:

```bash
python3 scripts/run_faiss_baseline.py \
  --data-root data/lightcmr_bench \
  --task coco \
  --M 4 \
  --Ks 256 \
  --index-type pq \
  --save-model-dir faiss_models \
  --output-dir runs/faiss_baseline
```

Train TGRC-PQ on top of the fixed backbone:

```bash
python3 scripts/train_decoder_calibrator.py \
  --data-root data/lightcmr_bench \
  --task coco \
  --M 4 \
  --Ks 256 \
  --baseline-type pq \
  --pq-init-dir faiss_models \
  --output-dir runs/example_coco_pq_M4 \
  --hidden-dim 512 \
  --lr 2e-4 \
  --batch-size 1024 \
  --epochs 80 \
  --patience 10 \
  --rec-weight 1.0 \
  --cross-rec-weight 1.0 \
  --qcl-weight 0.10 \
  --cl-weight 0.01 \
  --teacher-rank-weight 0.10 \
  --teacher-topk 16 \
  --teacher-temperature 0.04 \
  --seed 1
```

## Reproduce the Main Tables

The locked recipe in `configs/locked_tgrc_pq_main.json` corresponds to the
reported 3-seed PQ/OPQ/RQ experiments over Flickr30K, COCO, and OpenImages.

```bash
BASELINE_TYPES="pq opq rq" SEEDS="1 2 3" bash scripts/run_locked_main_table.sh
python3 scripts/aggregate_locked_main_table_stats.py
```

The resulting aggregate table is written to:

```text
runs/locked_main_table/summary/locked_main_table_aggregate.csv
```

The included aggregate summary is available at:

```text
results/locked_main_table/summary/locked_main_table_aggregate.csv
```

## Supplementary Experiments

Component ablation and hyperparameter sensitivity use COCO, PQ, `M=4`,
`Ks=256`, and seeds 1-3:

```bash
bash scripts/run_supplementary_experiments.sh
python3 scripts/collect_supplementary_experiments.py
```

The included summaries are under:

```text
results/supplementary_experiments/summary/
```

## Implementation Notes

- Stored gallery code length is fixed by the Faiss backbone: `bits = M * log2(Ks)`.
- TGRC-PQ calibrates decoded gallery features and original query features; it
  does not relearn the Faiss codebooks.
- Teacher features are used only for training losses, not for test-time search.
- Main checkpoints are selected by validation average recall, then evaluated on
  the held-out test split.
