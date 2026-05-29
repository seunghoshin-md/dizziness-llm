# Structured Information Extraction From Korean ENT Dizziness Notes: A Synthetic Benchmark of Open-Source Large Language Models

Reproducibility package for the study benchmarking open-source large language models (LLMs)
for structured information extraction from Korean ear–nose–throat (ENT) outpatient dizziness
notes, using a programmatically generated synthetic dataset stratified by code-mix burden (CMB).

> **No real patient records, identifiable clinical information, or hospital electronic medical
> record (EMR) content were used or released at any stage of this study.** The synthetic dataset
> is fully deterministic and re-derivable from the included generator.

## Overview

We constructed a 200-case synthetic dataset emulating Korean ENT dizziness notes (code-mixed
Korean–English), developed and froze a v5 system prompt on a prompt-development cohort (v2),
and evaluated six model–quantization configurations on a held-out test set (v3) using a
14-slot codebook anchored to the TiTrATE framework and the GRACE-3 guideline. All inference
was performed locally on Apple Silicon using the MLX framework; no external APIs were used.

| Configuration | Parameters | Quantization | Specialization |
|---|---|---|---|
| MedGemma 1.5 4B | 4B | 4-bit / 8-bit / bfloat16 | Medical |
| Gemma 3 12B | 12B | 8-bit | General-purpose |
| Qwen 3 14B | 14B | 8-bit | General-purpose (multilingual) |
| Llama 3.3 70B | 70B | 4-bit | General-purpose |

## Repository structure

```
dizziness-llm/
├── README.md
├── LICENSE                # MIT (code)
├── LICENSE-DATA           # CC BY 4.0 (synthetic data, codebook)
├── CITATION.cff
├── codebook_v1.md         # 14-slot schema + syndromic taxonomy + decision tree
├── data/
│   ├── generate_synthetic_v2.py        # deterministic note + gold-label generator
│   ├── synthetic_v2_input.csv          # v2 prompt-development cohort (n=200, seed=20260423)
│   ├── synthetic_v2_gold.csv
│   ├── synthetic_v3_holdout_input.csv  # v3 held-out test set (n=200, seed=20260424)
│   └── synthetic_v3_holdout_gold.csv
├── code/
│   ├── generate_synthetic_v3_holdout.py
│   ├── infer.py            # MLX inference; v5 SYSTEM_PROMPT lives here
│   ├── infer_v4.py         # onset-first ablation prompt (v4)
│   ├── infer_v5_noAP.py    # anti-pattern-removed ablation prompt (v5-noAP)
│   ├── evaluate.py         # strict-denominator scoring + macro/F1
│   ├── bootstrap_ci.py     # 1,000-iteration percentile bootstrap
│   ├── paired_bootstrap.py # paired bootstrap comparisons
│   ├── macro_sensitivity_v3.py, syndrome_balanced.py, measure_memory.py
│   └── plot_*_v3.py        # figure-generation scripts
├── figures/
│   ├── figure{1..5}*_v3.{png,pdf}      # main figures
│   ├── figure_s5_*, figure_s6_*        # supplementary figures
│   └── scripts/            # standalone copies of figure-generation scripts
└── results/
    ├── eval_*_v5_holdout_report.txt        # per-configuration evaluation reports (v3)
    ├── ci_*_v5_holdout.txt                 # bootstrap CIs (v3)
    ├── paired_*_v3_holdout.txt             # paired bootstrap comparisons (v3)
    ├── supplementary_s1_full_ci.csv        # Supplementary Table S1 (per-slot CIs, v2 cohort)
    └── ...
```

> Files without the `holdout`/`v3` suffix correspond to the v2 prompt-development cohort and
> are retained for transparency; all **primary analyses** in the manuscript use the v3 held-out
> files (suffixed `_holdout` / `_v3`).

## Reproducing the benchmark

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # mlx, mlx-lm, numpy, scipy, pandas, matplotlib

# Regenerate the synthetic datasets (deterministic)
python data/generate_synthetic_v2.py                 # v2 cohort (seed 20260423)
python code/generate_synthetic_v3_holdout.py         # v3 held-out (seed 20260424)

# Inference (example), scoring, and bootstrap
python code/infer.py --model mlx-community/medgemma-1.5-4b-it-8bit --data data/synthetic_v3_holdout_input.csv
python code/evaluate.py
python code/bootstrap_ci.py
python code/paired_bootstrap.py
```

## Pinned model revisions (mlx-community on Hugging Face)

| Configuration | Hugging Face identifier | Revision |
|---|---|---|
| MedGemma 1.5 4B 4-bit | mlx-community/medgemma-1.5-4b-it-4bit | 762746b7a72b |
| MedGemma 1.5 4B 8-bit | mlx-community/medgemma-1.5-4b-it-8bit | 0e710fff7dfc |
| MedGemma 1.5 4B bfloat16 | mlx-community/medgemma-1.5-4b-it-bfloat16 | 7b0963b52c8e |
| Gemma 3 12B 8-bit | mlx-community/gemma-3-12b-it-8bit | e7a87a6f5e32 |
| Qwen 3 14B 8-bit | mlx-community/Qwen3-14B-8bit | da33cf28f066 |
| Llama 3.3 70B 4-bit | mlx-community/Llama-3.3-70B-Instruct-4bit | de2dfaf56839 |

## License

- **Code** (`code/`, `figures/`): MIT License (see `LICENSE`).
- **Synthetic data and codebook** (`data/`, `codebook_v1.md`): CC BY 4.0 (see `LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the manuscript and this repository.

## Funding

Supported by the National Research Foundation of Korea (NRF) grant funded by the Korean
government (MSIT) (RS-2024-00352526).
