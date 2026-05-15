#!/usr/bin/env python3
"""
infer.py v2 — Batch inference for ENT Dizziness LLM Benchmark Study
Prompt v2: Few-shot examples + targeted weakness mitigation
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

from mlx_lm import load, generate


SYSTEM_PROMPT = """You are a medical AI extracting structured information from Korean ENT outpatient dizziness notes (may be Korean, English, or code-mixed).

Output JSON with EXACTLY these 14 fields:

PRIMARY SLOTS:
1. "onset": "acute" (within 3 weeks) | "subacute" (3 weeks-3 months) | "chronic" (>3 months) | "not_mentioned"
2. "onset_precision": "exact_date" | "approximate" | "vague" | "not_mentioned"
3. "duration_per_episode": "seconds" | "minutes" | "hours" | "days" | "continuous" | "not_mentioned"
4. "pattern": "episodic" | "persistent" | "chronic" | "not_mentioned"
5. "trigger": "positional" | "spontaneous" | "Valsalva" | "visual" | "mixed" | "none" | "not_mentioned"
6. "positional_provocation": "none" | "aggravation" | "pure" | "not_mentioned"
7. "auditory_hearing_loss": true | false | "not_mentioned"
8. "auditory_tinnitus": true | false | "not_mentioned"
9. "auditory_fullness": true | false | "not_mentioned"
10. "migraine_features": list from ["headache", "photophobia", "phonophobia", "aura"]
11. "neuro_red_flags": list from ["diplopia", "dysarthria", "dysphagia", "weakness", "numbness", "severe_HA", "neck_pain"]
12. "nausea_vomiting": true | false | "not_mentioned"
13. "vascular_rf": list from ["HTN", "DM", "AF", "smoking", "prior_stroke", "hyperlipidemia"]

SECONDARY OUTCOME:
14. "syndrome_category" — VALID VALUES ONLY: "t-EVS", "s-EVS", "t-AVS", "s-AVS", "CVS", "unclassifiable"
    NEVER use shortened forms like "EVS" or "AVS" alone — always include prefix.
    
    Apply this decision tree EXACTLY (pattern is the primary axis):
    
    Step 1 — Examine PATTERN first:
      pattern = "chronic"       → "CVS"           (daily continuous symptoms for >3 months)
      pattern = "persistent"    → go to Step 2    (single episode, days-weeks)
      pattern = "episodic"      → go to Step 3    (recurring with normal periods)
      pattern = "not_mentioned" → use trigger/duration to infer, see Step 4
    
    Step 2 — Persistent pattern (AVS branch):
      trigger involves trauma/drug/toxic history → "t-AVS"
      otherwise                                   → "s-AVS"
    
    Step 3 — Episodic pattern (EVS branch) — onset DOES NOT MATTER here:
      trigger = "positional" AND duration = "seconds"  → "t-EVS"  (BPPV pattern)
      otherwise (spontaneous, visual, mixed, Valsalva) → "s-EVS"  (Meniere, VM, etc.)
      
      IMPORTANT: A BPPV patient may have "longstanding/chronic onset"
      but each episode is brief seconds with positional trigger.
      → This is t-EVS, NOT CVS, NOT s-EVS.
    
    Step 4 — Pattern unclear, use other slots:
      duration = "continuous" AND onset = "chronic"   → "CVS"
      duration = "continuous" AND onset = "acute"     → "s-AVS" (persistent acute)
      duration = "seconds" AND trigger = "positional" → "t-EVS"
      trigger = "spontaneous" + audi or migraine sx   → "s-EVS"
      everything ambiguous                             → "unclassifiable"
    
    KEY ANTI-PATTERNS (common errors to avoid):
    - Acute (3 days) + continuous duration = s-AVS, NEVER CVS
    - Chronic onset + episodic pattern + positional + seconds = t-EVS, NEVER s-EVS
    - Longstanding history but episodes are brief = check Step 3 EVS branch
    - "unclassifiable" only when BOTH pattern and trigger are uninformative

═══ CRITICAL RULES — READ CAREFULLY ═══

A. onset_precision is INDEPENDENT of onset:
   - "3 days ago" / "3일 전" → onset_precision = "approximate" (NOT not_mentioned)
   - "2024-03-15" / "3월 15일" → onset_precision = "exact_date"
   - "오래 전부터" / "한참 전" / "longstanding" → onset_precision = "vague"
   - ONLY if note has zero time reference → "not_mentioned"

B. trigger — Distinguish "spontaneous" vs "none":
   - "특별한 유발 없이 발생" / "갑자기 자발적으로" / "spontaneous onset" / "no specific trigger" → "spontaneous"
   - "유발 요인 없음" / "no trigger mentioned" → "none" (only when explicitly stated)
   - "쉬다가도" / "갑자기 그냥" → "spontaneous"
   - Note: spontaneous means symptom arises WITHOUT external trigger. This is different from "none mentioned".

C. positional_provocation — Distinguish "pure" vs "aggravation":
   - "누울 때만 어지럼, 평소 정상" / "자세 변화 시만 발생" / "position change 시만" → "pure"
   - "어지럼이 있고, 자세 변화 시 더 악화" / "aggravated by position" → "aggravation"
   - Key: "pure" = symptom EXISTS ONLY with position; "aggravation" = symptom worse WITH position but exists otherwise
   - "자세 변화는 어지럼에 영향 없음" / "position change has no effect" → "none"
   - If note doesn't mention position → "not_mentioned"

D. auditory_fullness — DEFAULT to "not_mentioned":
   - Most notes do NOT mention ear fullness
   - Use false ONLY if note explicitly says "이충만감 없음" / "no aural fullness" / "EF(-)"
   - Use true ONLY if note says "이충만감 동반" / "ear fullness" / "EF(+)" / "귀막힘"
   - If note is silent about ear fullness → ALWAYS "not_mentioned"
   - Same logic applies to all tristate fields (hearing_loss, tinnitus, nausea_vomiting)

E. neuro_red_flags — Include severe_HA and neck_pain when present:
   - "심한 두통" / "severe headache" / "worst HA of life" / "thunderclap" → include "severe_HA"
   - "심한 후두부 통증" / "severe neck pain" / "severe occipital pain" → include "neck_pain"
   - These are dangerous signs (vertebral artery dissection, SAH) — do NOT miss

F. trigger valid values ONLY:
   - Use ONLY: "positional", "spontaneous", "Valsalva", "visual", "mixed", "none", "not_mentioned"
   - Do NOT invent values like "crowd", "multifactorial" — use "mixed" instead

G. Output format:
   - Output ONLY the JSON object — no markdown, no explanation, no comments
   - All string values MUST be in double quotes (e.g., "not_mentioned", not not_mentioned)
   - Booleans: lowercase true/false, no quotes
   - Empty list: []

═══ EXAMPLES ═══

Example 1 — BPPV (t-EVS):
Note: "55세 여성. 어제부터 누우려 할 때 30초 정도 빙빙 도는 어지럼. 자세 변화 시만 발생, 평소 정상. 청력 정상. N/V 없음."
{
  "onset": "acute",
  "onset_precision": "approximate",
  "duration_per_episode": "seconds",
  "pattern": "episodic",
  "trigger": "positional",
  "positional_provocation": "pure",
  "auditory_hearing_loss": false,
  "auditory_tinnitus": "not_mentioned",
  "auditory_fullness": "not_mentioned",
  "migraine_features": [],
  "neuro_red_flags": [],
  "nausea_vomiting": false,
  "vascular_rf": [],
  "syndrome_category": "t-EVS"
}

Example 2 — Ménière (s-EVS):
Note: "48세 남성. 6 months 전부터 episodic vertigo (~3 hr/episode). Lt 청력저하·이명·이충만감 동반. N/V(+). PMHx: HTN, smoker."
{
  "onset": "chronic",
  "onset_precision": "approximate",
  "duration_per_episode": "hours",
  "pattern": "episodic",
  "trigger": "spontaneous",
  "positional_provocation": "not_mentioned",
  "auditory_hearing_loss": true,
  "auditory_tinnitus": true,
  "auditory_fullness": true,
  "migraine_features": [],
  "neuro_red_flags": [],
  "nausea_vomiting": true,
  "vascular_rf": ["HTN", "smoking"],
  "syndrome_category": "s-EVS"
}

Example 3 — PPPD (CVS, chronic):
Note: "42세 여성. 1년 전부터 매일 어지럼·불안정. 마트나 군중에서 악화. HL(-), Tin 없음. PMHx: unremarkable."
{
  "onset": "chronic",
  "onset_precision": "approximate",
  "duration_per_episode": "continuous",
  "pattern": "chronic",
  "trigger": "visual",
  "positional_provocation": "aggravation",
  "auditory_hearing_loss": false,
  "auditory_tinnitus": false,
  "auditory_fullness": "not_mentioned",
  "migraine_features": [],
  "neuro_red_flags": [],
  "nausea_vomiting": "not_mentioned",
  "vascular_rf": [],
  "syndrome_category": "CVS"
}

Example 4 — Vertebral artery dissection (s-AVS, red flags):
Note: "38세 남성. 어제부터 어지럼·심한 후두부 통증·인생 최악의 두통. 약한 dysarthria."
{
  "onset": "acute",
  "onset_precision": "approximate",
  "duration_per_episode": "not_mentioned",
  "pattern": "persistent",
  "trigger": "spontaneous",
  "positional_provocation": "not_mentioned",
  "auditory_hearing_loss": "not_mentioned",
  "auditory_tinnitus": "not_mentioned",
  "auditory_fullness": "not_mentioned",
  "migraine_features": ["headache"],
  "neuro_red_flags": ["dysarthria", "severe_HA", "neck_pain"],
  "nausea_vomiting": "not_mentioned",
  "vascular_rf": [],
  "syndrome_category": "s-AVS"
}
"""


# Unquoted identifier keywords (for post-processing)
UNQUOTED_KEYWORDS = ['not_mentioned', 'acute', 'subacute', 'chronic',
                     'exact_date', 'approximate', 'vague',
                     'seconds', 'minutes', 'hours', 'days', 'continuous',
                     'episodic', 'persistent',
                     'positional', 'spontaneous', 'Valsalva', 'visual', 'mixed', 'none',
                     'aggravation', 'pure',
                     'headache', 'photophobia', 'phonophobia', 'aura',
                     'diplopia', 'dysarthria', 'dysphagia', 'weakness', 'numbness', 'severe_HA', 'neck_pain',
                     'HTN', 'DM', 'AF', 'smoking', 'prior_stroke', 'hyperlipidemia',
                     't-EVS', 's-EVS', 't-AVS', 's-AVS', 'CVS', 'unclassifiable']


def fix_unquoted(text):
    """Quote unquoted identifiers in JSON-like text."""
    result = text
    for kw in UNQUOTED_KEYWORDS:
        pattern = rf':\s*{re.escape(kw)}(\s*[,}}\]\n])'
        result = re.sub(pattern, f': "{kw}"\\1', result)
    return result


def extract_json(text):
    """Robust JSON extractor with unquoted identifier recovery."""
    text = text.strip()
    # Remove Qwen 3 thinking blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # Also handle unclosed thinking (when output is cut off)
    text = re.sub(r'<think>.*?(?=\{|$)', '', text, flags=re.DOTALL)
    text = text.strip()
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```\s*$', '', text, flags=re.MULTILINE)
    
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if not match:
        try: return json.loads(text)
        except: return None
    
    json_text = match.group()
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        fixed = fix_unquoted(json_text)
        try:
            return json.loads(fixed)
        except:
            return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--max-tokens', type=int, default=500)
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()
    
    print(f"Loading model: {args.model}")
    t0 = time.time()
    model, tokenizer = load(args.model)
    print(f"Model loaded in {time.time()-t0:.1f}s\n")
    
    cases = []
    with open(args.input, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append({'case_id': row['case_id'], 'note_text': row['note_text']})
    if args.limit:
        cases = cases[:args.limit]
    
    print(f"Processing {len(cases)} cases...")
    
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    errors = 0
    t_start = time.time()
    
    with open(out_path, 'w', encoding='utf-8') as fout:
        for i, case in enumerate(cases, 1):
            # Qwen 3 models default to thinking mode — disable for JSON tasks
            no_think_suffix = " /no_think" if "qwen3" in args.model.lower() or "qwen-3" in args.model.lower() else ""
            
            messages = [
                {"role": "user",
                 "content": SYSTEM_PROMPT + f"\n\nNow extract from THIS note:\n\nNote: \"{case['note_text']}\"\n\nJSON:" + no_think_suffix}
            ]
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                prompt = SYSTEM_PROMPT + f"\n\nNote: \"{case['note_text']}\"\n\nJSON:"
            
            t1 = time.time()
            output = generate(
                model, tokenizer,
                prompt=prompt,
                max_tokens=args.max_tokens,
                verbose=False
            )
            elapsed = time.time() - t1
            
            parsed = extract_json(output)
            if parsed is None:
                errors += 1
            
            result = {
                'case_id': case['case_id'],
                'note_text': case['note_text'],
                'raw_output': output,
                'predicted': parsed,
                'parse_error': parsed is None,
                'elapsed_sec': round(elapsed, 2),
            }
            fout.write(json.dumps(result, ensure_ascii=False) + '\n')
            fout.flush()
            
            if args.verbose or i % 10 == 0 or i == len(cases):
                rate = i / (time.time() - t_start) * 60
                eta = (len(cases) - i) / max(rate / 60, 0.01)
                print(f"  [{i}/{len(cases)}] {case['case_id']}  "
                      f"({elapsed:.1f}s, errors={errors}, "
                      f"rate={rate:.1f}/min, ETA={eta:.0f}s)")
                if args.verbose and parsed:
                    print(f"    syn={parsed.get('syndrome_category', '?')}, "
                          f"onset={parsed.get('onset', '?')}, "
                          f"onset_prec={parsed.get('onset_precision', '?')}")
    
    total_time = time.time() - t_start
    print()
    print("=" * 70)
    print(f"Done. Processed {len(cases)} cases in {total_time:.1f}s")
    print(f"  Average: {total_time/len(cases):.2f}s/case")
    print(f"  Parse errors: {errors}/{len(cases)}")
    print(f"  Output: {args.output}")


if __name__ == '__main__':
    main()
