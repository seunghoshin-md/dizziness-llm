# Codebook v1 — Slot schema and syndromic taxonomy

This codebook is used for both deterministic gold-label generation and model evaluation.
It defines **14 slots** (13 primary symptom-level slots + 1 secondary syndromic outcome) and a
**six-class syndromic taxonomy**, aligned with the TiTrATE framework, the 2023 GRACE-3 guideline,
and the Bárány Society consensus criteria for PPPD.

Scoring:
- **enum** / **tristate** slots → exact-match accuracy
- **list** slots → item-level micro-F1 over the slot-specific vocabulary
- Missing/unparseable predictions are counted as incorrect (strict-denominator rule)

## Primary slots (n = 13)

| # | Slot | Type | Allowed values | Dimension |
|---|------|------|----------------|-----------|
| 1 | `onset` | enum | acute (<3 wk), subacute (3 wk–3 mo), chronic (>3 mo), not_mentioned | Temporal |
| 2 | `onset_precision` | enum | exact_date, approximate, vague, not_mentioned | Temporal |
| 3 | `duration_per_episode` | enum | seconds, minutes, hours, days, continuous, not_mentioned | Temporal |
| 4 | `pattern` | enum | episodic, persistent, chronic, not_mentioned | Temporal |
| 5 | `trigger` | enum | positional, spontaneous, Valsalva, visual, mixed, none, not_mentioned | Provocation |
| 6 | `positional_provocation` | enum | none, aggravation, pure, not_mentioned | Provocation |
| 7 | `auditory_hearing_loss` | tristate | true, false, not_mentioned | Audiovestibular |
| 8 | `auditory_tinnitus` | tristate | true, false, not_mentioned | Audiovestibular |
| 9 | `auditory_fullness` | tristate | true, false, not_mentioned | Audiovestibular |
| 10 | `migraine_features` | list (F1) | headache, photophobia, phonophobia, aura | Associated |
| 11 | `neuro_red_flags` | list (F1) | diplopia, dysarthria, dysphagia, weakness, numbness, severe_HA, neck_pain | Associated (critical) |
| 12 | `nausea_vomiting` | tristate | true, false, not_mentioned | Associated |
| 13 | `vascular_rf` | list (F1) | HTN, DM, AF, smoking, prior_stroke, hyperlipidemia | Risk factors |

## Secondary outcome slot

| # | Slot | Type | Allowed values |
|---|------|------|----------------|
| 14 | `syndrome_category` | enum | t-EVS, s-EVS, t-AVS, s-AVS, CVS, unclassifiable |

## Syndromic taxonomy

| Value | Definition | Representative diagnoses | Gold count (v3) |
|-------|-----------|--------------------------|-----------------|
| t-EVS | Triggered Episodic Vestibular Syndrome | BPPV | 60/200 |
| s-EVS | Spontaneous Episodic Vestibular Syndrome | Ménière disease, VM, TIA | 60/200 |
| t-AVS | Triggered Acute Vestibular Syndrome | Trauma-/drug-induced acute vertigo | 0/200 (empty by design) |
| s-AVS | Spontaneous Acute Vestibular Syndrome | Posterior circulation stroke, VN | 45/200 |
| CVS | Chronic Vestibular Syndrome | PPPD | 25/200 |
| unclassifiable | Insufficient/contradictory features | — | 10/200 |

## Decision logic (pattern-first)

The `pattern` slot is the primary classification axis; auditory, migrainous, neurological, and
vascular slots refine the diagnosis within each branch.

```
Step 1 — Examine PATTERN first:
  pattern = chronic       → CVS
  pattern = persistent    → Step 2 (AVS branch)
  pattern = episodic      → Step 3 (EVS branch)
  pattern = not_mentioned → Step 4 (fallback)

Step 2 — Persistent (AVS branch):
  trigger involves trauma/drug/toxic → t-AVS
  otherwise                          → s-AVS

Step 3 — Episodic (EVS branch) — onset DOES NOT MATTER here:
  trigger = positional AND duration = seconds → t-EVS (BPPV)
  otherwise                                   → s-EVS (Ménière, VM, ...)

Step 4 — Pattern unclear, use other slots:
  duration = continuous AND onset = chronic → CVS
  duration = continuous AND onset = acute   → s-AVS
  duration = seconds AND trigger = positional → t-EVS
  trigger = spontaneous + auditory/migraine sx → s-EVS
  everything ambiguous → unclassifiable
```

### Anti-patterns (must not violate)

- **Anti-pattern A:** Acute-onset continuous vertigo lasting several days → **s-AVS**, never CVS.
- **Anti-pattern B:** Longstanding positional vertigo consistent with BPPV → **t-EVS**, never s-EVS or CVS.

## Notes

- Tristate variables preserve the distinction between explicit negation (e.g., "no tinnitus",
  "Tin(-)") and non-mention; conflating these impairs BPPV classification.
- The full v5 system prompt that operationalizes this codebook is reproduced verbatim in the
  manuscript Supplementary Methods S1 and corresponds to the `SYSTEM_PROMPT` variable in
  `code/infer.py`.
