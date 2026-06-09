# Result Summaries

This directory contains compact result summaries for TGRC-PQ experiments.

```text
locked_main_table/summary/
  locked_main_table_aggregate.csv   # PQ/OPQ/RQ main table, 3-seed mean/std
  codeword_usage_summary.csv        # codeword usage table
  codeword_usage_detailed.csv       # per-task/modality/subspace usage details

supplementary_experiments/summary/
  component_ablation.csv            # COCO PQ M=4 component ablation
  hyperparameter_sensitivity.csv    # COCO PQ M=4 sensitivity table

faiss_baseline/
  *_faiss_results.csv/jsonl         # raw uncalibrated Faiss baseline logs

qualitative_rank_evidence/
  selected examples and manifest only
```

Full rank files, selected images, contact sheets, checkpoints, and Faiss binary
indexes are stored in the sibling artifact bundle rather than this code repo.
