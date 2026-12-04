# P10 — Multimodal aspect sentiment classification

**Reference:** Liu, Z., Lin, J., Chen, Y., and Dong, Y. (2025). *Multimodal Aspect-Based Sentiment Analysis with External Knowledge and Multi-granularity Image-Text Features*. Neural Processing Letters. DOI: [10.1007/s11063-025-11737-x](https://doi.org/10.1007/s11063-025-11737-x).

## Research scope

Independent, limited-resource transfer study of **gold-aspect multimodal sentiment classification (MASC)** on the original Twitter-2015 split. It does **not** reproduce the paper's EKMG architecture or the joint extraction task (JMABSA).

The published EKMG combines BART-base, ResNet-101 global vision, Faster R-CNN regions, Abstract Meaning Representation (AMR), image tags, syntactic/constituency features and joint extraction objectives. It was trained for 45 epochs on an NVIDIA A100. Reported Twitter-2015 MASC accuracy / F1 were 80.3 / 76.5%; these are literature reference values, **not** results of this repository.

## Transfer architecture

- **Finetuned text encoder:** pretrained BERT-base-uncased, paired input `[tweet, aspect]`, token segment-conditioned representation and multi-kernel (3, 5) contextual convolution.
- **Vision:** ImageNet-pretrained ResNet18. Frozen convolutional stem and layers 1–3; layer 4 fine-tuned. Both global pooled features and 7×7 spatial features are incorporated through aspect-query attention.
- **External visual label semantics:** top-five ImageNet category predictions from the pretrained visual classifier, projected into BERT's pretrained lexical embedding space. This is a compact *image-tag side channel*, not AMR knowledge or equivalent to EKMG's knowledge mechanism.
- **Fusion:** aspect-conditioned attention, visual gating and feature concatenation; multiclass cross-entropy for negative, neutral, positive.
- **Independent control:** a separately trained, finetuned BERT text-only model with the same train/dev/test data, number of epochs and selection criterion.

## Evaluation protocol

Five epochs per variant, fixed seed, microbatch 4 and two-step gradient accumulation. Select each best checkpoint exclusively by development-set **Macro-F1**. Evaluate the held-out test once per selected model. Fixed multimodal checkpoint is also evaluated under `no_image`, `no_tags` and deterministically shuffled test images. Report Accuracy, Macro-F1, Micro-F1, per-class metrics and confusion matrices. For single-label multiclass classification, Micro-F1 equals Accuracy.

Dataset provenance: `CopotronicRifat/TwitterDataMABSA`, original Twitter-2015 3179/1122/1037 records. Reuses the locally downloaded and audited real images from P05; training does not use any P05 frozen-feature caches.

The **official code or end-to-end published EKMG scores are not reproduced**. Direct numerical comparisons with EKMG's JMABSA and MATE metrics are invalid; MASC comparisons are contextual, owing to different architectures and optimization budgets.

## Reproducibility

CLI entrypoint: `paper-reproductions/scripts/p10_run.py`; commands are `--mode check`, `--mode prepare` and `--mode train`. Default run: Twitter-2015, five epochs, seed 42, CUDA. Data audit includes split sizes, label counts, SHA-256 for each TSV, overlap checks, and confirmation of image coverage. Checkpoints are local under `runs/p10_ekmg/`; provenance and test statistics are written to `results/p10_ekmg/`. Training refuses to overwrite an existing run.

## Limitations

Single seed, five epochs, 6 GB GPU deployment and ResNet18 visual tagging are limitations. Effect of ImageNet category supervision is tested via ablation; the approach does not claim author-level knowledge or official architecture parity. Follow-up should include multiple seeds and an official-code replication when resources allow.
