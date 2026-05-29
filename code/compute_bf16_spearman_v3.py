"""Compute Spearman correlation for MedGemma 4B bf16 on v3 holdout.

Mirrors whatever was used to produce cmb_trend_correlation_v3.txt for the
other 5 configurations. Run only if bf16 ρ needed separately.

Usage:
    cd ~/research/dizziness-llm
    python3 code/compute_bf16_spearman_v3.py
"""
import json
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr


# -------------------------------------------------------------------
# 1) Load v3 input notes and compute per-case English content %
#    (same formula used in §3.4: ASCII letters / non-whitespace chars)
# -------------------------------------------------------------------
def english_pct(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    eng = sum(1 for c in non_ws if c.isascii() and c.isalpha())
    return 100.0 * eng / len(non_ws)


v3_in = pd.read_csv('data/synthetic_v3_holdout_input.csv')
v3_in['eng_pct'] = v3_in['note_text'].apply(english_pct)
eng_by_case = v3_in.set_index('case_id')['eng_pct']

# -------------------------------------------------------------------
# 2) Load bf16 predictions + gold labels, compute per-case macro and
#    syndrome correctness
# -------------------------------------------------------------------
PRED_FILE = 'results/pred_medgemma_4b_bf16_v5_holdout.jsonl'
GOLD_FILE = 'data/synthetic_v3_holdout_gold.jsonl'  # adjust if different name

print(f"Loading predictions: {PRED_FILE}")
preds = {}
with open(PRED_FILE) as f:
    for line in f:
        rec = json.loads(line)
        preds[rec['case_id']] = rec.get('prediction', rec)

print(f"Loading gold: {GOLD_FILE}")
golds = {}
with open(GOLD_FILE) as f:
    for line in f:
        rec = json.loads(line)
        golds[rec['case_id']] = rec.get('gold', rec)

# 14 slots from codebook v1
SLOTS = [
    'onset', 'onset_precision', 'duration_per_episode', 'pattern',
    'trigger', 'positional_provocation',
    'auditory_hearing_loss', 'auditory_tinnitus', 'auditory_fullness',
    'migraine_features', 'neuro_red_flags', 'nausea_vomiting',
    'vascular_rf', 'syndrome_category',
]
LIST_SLOTS = {'migraine_features', 'neuro_red_flags', 'vascular_rf'}


def slot_score(slot, p, g):
    """Match the per-case macro definition used in §3.4 — equal-weight
    slot-level accuracies/F1s averaged across 14 slots."""
    if slot in LIST_SLOTS:
        pset = set(p if isinstance(p, list) else [])
        gset = set(g if isinstance(g, list) else [])
        if not pset and not gset:
            return 1.0
        tp = len(pset & gset)
        if not pset or not gset:
            return 0.0
        prec = tp / len(pset)
        rec = tp / len(gset)
        return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    else:
        return 1.0 if p == g else 0.0


rows = []
for cid, gold in golds.items():
    pred = preds.get(cid, {})
    if not isinstance(pred, dict):
        pred = {}
    scores = [slot_score(s, pred.get(s), gold.get(s)) for s in SLOTS]
    macro = sum(scores) / len(scores)
    syn = 1 if pred.get('syndrome_category') == gold.get('syndrome_category') else 0
    rows.append({'case_id': cid, 'macro': macro, 'syndrome': syn})

df = pd.DataFrame(rows).set_index('case_id').join(eng_by_case, how='inner')
print(f"\nJoined {len(df)} cases")

# -------------------------------------------------------------------
# 3) Spearman
# -------------------------------------------------------------------
rho_macro, p_macro = spearmanr(df['eng_pct'], df['macro'])
rho_syn, p_syn = spearmanr(df['eng_pct'], df['syndrome'])

print(f"\nMedGemma 4B bf16 (v3 holdout):")
print(f"  rho_macro = {rho_macro:+.3f}  (p = {p_macro:.3f})")
print(f"  rho_syn   = {rho_syn:+.3f}  (p = {p_syn:.3f})")

# Save in same format as cmb_trend_correlation_v3.txt
out_path = Path('results/cmb_trend_bf16_v3.txt')
out_path.write_text(
    f"MedGemma 4B bf16  rho_macro={rho_macro:+.3f}  rho_syn={rho_syn:+.3f}\n"
)
print(f"\nSaved: {out_path}")
