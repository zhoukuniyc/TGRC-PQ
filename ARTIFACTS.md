# Artifact Bundle

The large artifact bundle is hosted on Hugging Face:

```text
https://huggingface.co/datasets/zhoukun/LightCMR-Bench
```

The sibling directory `../tgrc_pq_openreview_artifacts` is the local mirror of
the hosted artifact layout. It is separated from this code repository because it
contains large feature files and binary model artifacts.

Expected artifact layout:

```text
tgrc_pq_openreview_artifacts/
  data_lightcmr_bench/              # full 64D/1024D feature dataset
  faiss_models/                     # saved PQ/OPQ/RQ Faiss indexes
  checkpoints/locked_main_table/    # trained TGRC-PQ checkpoints and logs
  supplementary_experiments_raw/    # raw ablation/sensitivity runs
  qualitative_rank_evidence/        # full rank files and selected images
  README.md
  MANIFEST.txt
```

The `data_lightcmr_bench` features are derived from Localized Narratives
(`https://google.github.io/localized-narratives/`) by extracting 64D student and
1024D teacher features with BEiT3-Large on the Flickr30K, COCO, and OpenImages
subsets. Please cite the original Localized Narratives paper when using the
artifact bundle.

Please also cite the TGRC-PQ paper when using the released code, features, or
artifact bundle:

```text
Zhou, Kun and HASSAN, FADRATUL HAFINAZ and Gan, Keng Hoon,
Attention-Guided Product Quantization for Efficient Cross-Modal Retrieval.
Available at SSRN: https://ssrn.com/abstract=6022619 or
http://dx.doi.org/10.2139/ssrn.6022619
```

After downloading the artifact bundle, copy or link these folders into the code
repository root:

```bash
mkdir -p data
ln -s ../tgrc_pq_openreview_artifacts/data_lightcmr_bench data/lightcmr_bench
ln -s ../tgrc_pq_openreview_artifacts/faiss_models faiss_models
```

Checkpoints are needed only for inspecting saved trained weights or regenerating
qualitative evidence from the exact saved model. They are not needed to rerun
training from scratch.
