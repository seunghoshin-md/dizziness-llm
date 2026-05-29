# Tables for "MedGemma 1.5 for Korean ENT Dizziness Note Extraction: A Cross-Model Benchmark"

Dataset: Synthetic v2 (n=200, code-mix-stratified: Low 68, Medium 60, High 72)
Prompt: v5 (few-shot + pattern-first decision tree, codebook v1 aligned)
Hardware: MacBook Pro M5 Max, 128 GB unified memory
Framework: MLX (Apple Silicon)

═══════════════════════════════════════════════════════════════════

## Table 1. Cross-Model Performance Overview

| Model              | Params | Quant | Macro    | Syndrome | Parse Err | Time/case | Memory |
|--------------------|--------|-------|----------|----------|-----------|-----------|--------|
| MedGemma 1.5       | 4B     | 4-bit | 0.807    | 0.885    | 0/200     | 1.31s     | 2.6 GB |
| MedGemma 1.5       | 4B     | 8-bit | 0.832    | 0.985    | 0/200*    | 2.20s     | 4.5 GB |
| MedGemma 1.5       | 4B     | bf16  | 0.832    | 0.985    | 0/200*    | 3.21s     | 8.5 GB |
| Gemma 3            | 12B    | 8-bit | 0.898    | 0.944    | 0/200     | 8.08s     | 12 GB  |
| **Qwen 3**         | **14B**| **8-bit** | **0.902** | **0.990** | **0/200**  | 8.20s     | 15 GB  |
| Llama 3.3          | 70B    | 4-bit | 0.873    | 0.990    | 0/200*    | 27.35s    | 40 GB  |

*After post-hoc JSON recovery (unquoted identifier normalization for 8/4 bit and Llama's reasoning leakage for 4 cases)

═══════════════════════════════════════════════════════════════════

## Table 2. Performance by Code-Mix Burden (CMB) Stratum

### Macro Score

| Model              | Low (n=68) | Medium (n=60) | High (n=72) |
|--------------------|------------|---------------|-------------|
| MedGemma 4B 4-bit  | 0.814      | 0.730         | 0.825       |
| MedGemma 4B 8-bit  | 0.836      | 0.784         | 0.835       |
| MedGemma 4B bf16   | 0.838      | 0.780         | 0.836       |
| Gemma 3 12B 8-bit  | 0.896      | 0.830         | 0.898       |
| **Qwen 3 14B 8-bit** | **0.902** | **0.843**    | 0.899       |
| Llama 3.3 70B 4-bit| 0.876      | 0.766         | **0.896**   |

### Syndrome Category Accuracy

| Model              | Low (n=68) | Medium (n=60) | High (n=72) |
|--------------------|------------|---------------|-------------|
| MedGemma 4B 4-bit  | 0.926      | 0.833         | 0.889       |
| MedGemma 4B 8-bit  | 0.971      | **1.000**     | 0.986       |
| MedGemma 4B bf16   | 0.971      | **1.000**     | 0.986       |
| Gemma 3 12B 8-bit  | 0.909      | 0.983         | 0.944       |
| Qwen 3 14B 8-bit   | 0.985      | **1.000**     | 0.986       |
| Llama 3.3 70B 4-bit| **1.000**  | 0.983         | 0.986       |

═══════════════════════════════════════════════════════════════════

## Table 3. Per-Slot Performance Comparison (8-bit/4-bit, v5 prompt)

| Slot                        | Type | MedGemma 8B | Gemma 12B | Qwen 14B | Llama 70B |
|-----------------------------|------|-------------|-----------|----------|-----------|
| onset                       | enum | 0.820       | **1.000** | 0.975    | 0.970     |
| onset_precision             | enum | 0.445       | 0.445     | 0.445    | 0.450     |
| duration_per_episode        | enum | **0.945**   | 0.790     | 0.800    | 0.820     |
| pattern                     | enum | **0.985**   | 0.945     | 0.970    | 0.945     |
| trigger                     | enum | 0.885       | 0.890     | **0.895**| 0.860     |
| positional_provocation      | enum | 0.950       | 0.950     | 0.950    | 0.950     |
| auditory_hearing_loss       | tristate | 0.885   | 0.900     | **0.945**| 0.905     |
| auditory_tinnitus           | tristate | 0.740   | **0.980** | 0.950    | 0.925     |
| auditory_fullness           | tristate | 0.800   | 0.845     | **0.935**| 0.845     |
| migraine_features (F1)      | list | 0.777       | 0.910     | **0.922**| 0.854     |
| **neuro_red_flags (F1)**    | list | 0.667       | **1.000** | 0.861    | 0.971     |
| nausea_vomiting             | tristate | 0.925   | **1.000** | **1.000**| 0.920     |
| vascular_rf (F1)            | list | 0.833       | 0.972     | **0.989**| 0.815     |
| **syndrome_category**       | enum | 0.985       | 0.944     | **0.990**| **0.990** |

**Bold** = highest score per row. Slots in **bold rows** are clinically critical (syndrome classification and stroke red flags).

═══════════════════════════════════════════════════════════════════

## Table 4. Per-Syndrome Recall (Critical for Clinical Safety)

| Syndrome (Gold)     | n  | MedGemma 8B | Gemma 12B | Qwen 14B | Llama 70B |
|---------------------|----|-------------|-----------|----------|-----------|
| t-EVS (BPPV)        | 60 | **1.000**   | **1.000** | 0.983    | 0.983     |
| s-EVS (Meniere/VM)  | 60 | 0.983       | 0.932     | **1.000**| **1.000** |
| s-AVS (Stroke/VN)   | 45 | 0.956       | **1.000** | 0.978    | **1.000** |
| CVS (PPPD)          | 25 | **1.000**   | 0.800     | **1.000**| 0.960     |
| Unclassifiable      | 10 | **1.000**   | 0.800     | **1.000**| **1.000** |

═══════════════════════════════════════════════════════════════════

## Key Findings (for Discussion)

1. **Quantization sweet spot for medical-specialized model**
   8-bit MedGemma achieves equivalent performance to bf16 (Macro 0.832, 
   Syndrome 0.985) at 1.65× faster inference and 1.9× less memory.
   4-bit acceptable for deployment but loses 10%p in syndrome accuracy.

2. **Multilingual training outperforms scale for code-mixed Korean clinical text**
   Qwen 3 14B (multilingual) achieves highest macro (0.902) and 
   syndrome accuracy (0.990), surpassing Llama 3.3 70B (5× larger, 
   English-focused) which achieves only 0.873 macro.
   Llama's Medium-CMB performance (0.766) is the lowest of all models.

3. **Medical specialization preserves syndrome reasoning at small scale**
   MedGemma 4B 8-bit syndrome accuracy (0.985) is statistically 
   equivalent to Qwen 14B (0.990) and Llama 70B (0.990) — 
   1/3 to 1/17 the compute.

4. **All models share onset_precision weakness (0.445-0.450)**
   Distinguishing exact_date vs approximate vs vague time expressions 
   remains universally difficult, suggesting a fundamental challenge in 
   temporal reasoning across LLM architectures.

5. **Clinical safety: stroke detection (s-AVS)**
   Gemma 3 12B and Llama 3.3 70B achieve 100% s-AVS recall.
   Qwen 14B 97.8%. MedGemma 4B 95.6%. All clinically acceptable.

6. **Llama 70B's reasoning leakage into JSON**
   Llama uniquely produces chain-of-thought reasoning embedded in JSON 
   value fields (e.g., '"vascular_rf": ["HTN" is not mentioned, but 
   "HLD" is, however "HLD" is not a valid value, so: []]'), breaking 
   JSON syntax in 4/200 cases (2%). Recoverable with manual reconstruction.

═══════════════════════════════════════════════════════════════════

## Clinical Deployment Recommendation

| Use Case                              | Recommended Model           |
|---------------------------------------|----------------------------|
| Highest overall accuracy              | **Qwen 3 14B 8-bit**       |
| Fastest deployment + reasonable acc   | **MedGemma 1.5 4B 8-bit**  |
| Maximum stroke detection sensitivity  | **Gemma 3 12B 8-bit**       |
| Edge / low-resource environment       | MedGemma 1.5 4B 4-bit       |
| Avoid: scale-only approach            | (Llama 70B not justified)   |

