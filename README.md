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
14-slot codebook anchored to the TiTrATE framework and the GRACE-3 guideline.

Configurations evaluated:

| Configuration | Parameters | Quantization | Specialization |
|---|---|---|---|
| MedGemma 1.5 4B | 4B | 4-bit | Medical |
| MedGemma 1.5 4B | 4B | 8-bit | Medical |
| MedGemma 1.5 4B | 4B | bfloat16 | Medical |
| Gemma 3 12B | 12B | 8-bit | General-purpose |
| Qwen 3 14B | 14B | 8-bit | General-purpose (multilingual) |
| Llama 3.3 70B | 70B | 4-bit | General-purpose |

All inference was performed locally on Apple Silicon using the MLX framework; no external
APIs were used.

## Repository structure

```
dizziness-llm/
├── README.md
├── LICENSE                  # MIT (code)
├── LICENSE-DATA             # CC BY 4.0 (synthetic data)
├── CITATION.cff
├── .gitignore
├── data/
│   ├── synthetic_v2.jsonl   # v2 prompt-development cohort (n=200, seed=20260423)
│   ├── synthetic_v3.jsonl   # v3 held-out test set (n=200, seed=20260424)
│   └── gold_labels/         # deterministic gold labels (v2, v3)
├── codebook/
│   └── codebook_v1.md       # 14-slot schema + syndromic taxonomy
├── prompts/
│   ├── system_prompt_v5.txt # frozen v5 system prompt (used for all primary analyses)
│   ├── prompt_v4_onset_first.txt
│   └── prompt_v5_noAP.txt   # v5 without anti-pattern catalogue (ablation)
├── src/
│   ├── generate_synthetic_v2.py  # deterministic note + gold-label generator
│   ├── validate_labels.py        # schema/semantic consistency validation
│   ├── infer.py                  # MLX inference (SYSTEM_PROMPT lives here)
│   ├── evaluate.py               # strict-denominator scoring + macro/F1
│   └── bootstrap.py              # 1,000-iteration percentile + paired bootstrap
├── results/
│   ├── per_configuration/        # per-config evaluation reports
│   └── supplementary_s1_full_ci.csv
└── figures/
    └── ...                       # figure-generation scripts (optional)
```

## Reproducing the benchmark

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # mlx, mlx-lm, numpy, scipy, etc.

# 2. Regenerate the synthetic datasets (deterministic)
python src/generate_synthetic_v2.py --seed 20260423 --out data/synthetic_v2.jsonl
python src/generate_synthetic_v2.py --seed 20260424 --out data/synthetic_v3.jsonl

# 3. Run inference for a given configuration
python src/infer.py --model mlx-community/medgemma-1.5-4b-it-8bit \
                    --data data/synthetic_v3.jsonl --out results/medgemma_4b_8bit.jsonl

# 4. Score and bootstrap
python src/evaluate.py --pred results/medgemma_4b_8bit.jsonl --gold data/gold_labels/v3
python src/bootstrap.py --pred results/medgemma_4b_8bit.jsonl --gold data/gold_labels/v3
```

## Pinned model revisions

All six configurations were obtained from the `mlx-community` organization on Hugging Face.
Exact 12-character commit hashes used to pin model revisions:

| Configuration | Hugging Face identifier | Revision |
|---|---|---|
| MedGemma 1.5 4B 4-bit | mlx-community/medgemma-1.5-4b-it-4bit | 762746b7a72b |
| MedGemma 1.5 4B 8-bit | mlx-community/medgemma-1.5-4b-it-8bit | 0e710fff7dfc |
| MedGemma 1.5 4B bfloat16 | mlx-community/medgemma-1.5-4b-it-bfloat16 | 7b0963b52c8e |
| Gemma 3 12B 8-bit | mlx-community/gemma-3-12b-it-8bit | e7a87a6f5e32 |
| Qwen 3 14B 8-bit | mlx-community/Qwen3-14B-8bit | da33cf28f066 |
| Llama 3.3 70B 4-bit | mlx-community/Llama-3.3-70B-Instruct-4bit | de2dfaf56839 |

## License

- **Code** (`src/`, `figures/`): MIT License (see `LICENSE`).
- **Synthetic data, codebook, prompts** (`data/`, `codebook/`, `prompts/`): Creative Commons
  Attribution 4.0 International (CC BY 4.0) (see `LICENSE-DATA`).

## Citation

If you use this dataset or code, please cite the manuscript and this repository. See
`CITATION.cff` for machine-readable metadata.

## Funding

Supported by the National Research Foundation of Korea (NRF) grant funded by the Korean
government (MSIT) (RS-2024-00352526).
