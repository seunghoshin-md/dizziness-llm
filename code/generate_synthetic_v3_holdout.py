#!/usr/bin/env python3
"""
Synthetic v2 Dataset Generator for ENT Dizziness LLM Benchmark Study
=====================================================================
Generates 200 synthetic Korean ENT outpatient dizziness notes with:
- 13 primary slot labels + 1 syndrome_category secondary outcome
- Code-mix burden stratified (Low / Medium / High)
- Syndrome category stratified by clinical realism
- Note length 200-500 chars (mimics actual outpatient notes)

Output:
  synthetic_v2_input.csv      : note_text + case_id (LLM input)
  synthetic_v2_gold.csv       : flat gold labels per case
  synthetic_v2_gold.jsonl     : JSON object per case (LLM target)
  synthetic_v2_summary.txt    : Distribution summary
"""

import json
import random
import re
from collections import defaultdict, Counter

random.seed(20260424)  # NEW SEED for held-out v3 generation
# NOTE: This is the held-out test set generator. v5 prompt is evaluated frozen against this set.
# v2 (seed=20260423) was the prompt-development cohort.

# =============================================================================
# Configuration
# =============================================================================
SYNDROME_DISTRIBUTION = {
    'BPPV':            60,  # t-EVS
    'Meniere':         30,  # s-EVS
    'VM':              30,  # s-EVS (Vestibular Migraine)
    'VN':              30,  # s-AVS (Vestibular Neuritis)
    'stroke':          15,  # s-AVS (AICA, vertebral dissection)
    'PPPD':            25,  # CVS
    'unclassifiable':  10,  # unclassifiable
}
assert sum(SYNDROME_DISTRIBUTION.values()) == 200

CODE_MIX_DISTRIBUTION = {
    'Low': 67,    # < 10% English
    'Medium': 67, # 10-25%
    'High': 66,   # >= 25%
}

# Syndrome → primary syndrome_category mapping
SYNDROME_TO_CATEGORY = {
    'BPPV': 't-EVS',
    'Meniere': 's-EVS',
    'VM': 's-EVS',
    'VN': 's-AVS',
    'stroke': 's-AVS',
    'PPPD': 'CVS',
    'unclassifiable': 'unclassifiable',
}


# =============================================================================
# Slot value templates — bilingual phrase banks
# =============================================================================

# ===== Onset expressions =====
ONSET_PHRASES = {
    'acute': {
        'Low':    ['어제부터', '3일 전부터', '오늘 아침부터', '며칠 전부터', '이번 주에', '갑자기 어제'],
        'Medium': ['3 days ago 어제부터', '어제 acute하게', '며칠 전 sudden onset', '5 days ago 시작', '2 days ago 갑자기'],
        'High':   ['acute onset 3 days ago', 'sudden onset yesterday', 'started 4 days ago', 'onset 2 days ago, persistent'],
    },
    'subacute': {
        'Low':    ['한 달 전부터', '약 6주 전부터', '두 달 전부터', '몇 주 전부터'],
        'Medium': ['약 1 month ago 시작', '6 weeks 전부터', '2 months ago onset'],
        'High':   ['subacute onset, 6 weeks ago', 'onset ~1 month ago, gradual', '8 weeks duration so far'],
    },
    'chronic': {
        'Low':    ['수년 전부터', '오래 전부터', '몇 년째', '6개월 이상', '1년 전부터'],
        'Medium': ['1년 이상 chronic하게', '6 months 이상 지속', '몇 년째 longstanding'],
        'High':   ['chronic >6mo duration', 'ongoing for >1 year', 'longstanding, multiple years'],
    },
}

ONSET_PRECISION_PHRASES = {
    'exact_date': {
        'Low':    ['2024년 3월 15일에', '12월 5일 오후 3시에 갑자기', '11월 20일에 정확히'],
        'Medium': ['On 2024-03-15', '12월 5일 sudden onset', 'Mar 10, 2024 갑자기'],
        'High':   ['Onset: 2024-03-15', 'Date of onset: Nov 20', 'Precise onset 2024-03-15 17:30'],
    },
    'approximate': {
        'Low':    ['3일 전', '지난주', '한 달 전쯤', '얼마 전', '2주 전쯤'],
        'Medium': ['3 days ago', 'last week쯤', '~1 month ago', 'a few weeks ago'],
        'High':   ['3-4 days ago', 'about 2 wks ago', '~1mo prior', 'several weeks back'],
    },
    'vague': {
        'Low':    ['한참 전부터', '꽤 오래 전', '오랫동안', '예전부터 가끔'],
        'Medium': ['오래 전 since long time', '한참 전부터, vague', 'unknown when started'],
        'High':   ['onset unclear', 'remote onset, vague', 'duration uncertain'],
    },
}

# ===== Duration =====
DURATION_PHRASES = {
    'seconds': {
        'Low':    ['30초 정도 지속', '한 번에 1분 이내', '잠깐 잠깐씩', '수초간만'],
        'Medium': ['~30 sec 지속', 'duration < 1 min', '한 번에 30 seconds 정도'],
        'High':   ['~30 sec/episode', 'duration <1 min', 'brief, seconds only'],
    },
    'minutes': {
        'Low':    ['한 번 어지러우면 30분 정도', '약 20분 정도 지속', '5~10분 어지럼 발작'],
        'Medium': ['한 번에 30 min 지속', 'duration ~20 min', '5~15 min episodes'],
        'High':   ['~30 min/episode', 'duration: minutes', '5-15 min episodes'],
    },
    'hours': {
        'Low':    ['한 번에 3시간 정도 지속', '약 4~5시간', '수시간 지속'],
        'Medium': ['~3 hr/episode 지속', 'duration: hours', '4~5 hr 정도'],
        'High':   ['3-4 hr/episode', 'duration: hours', '~5 hours each'],
    },
    'days': {
        'Low':    ['3일째 어지럼 지속', '며칠 동안 끊임없이', '하루 종일'],
        'Medium': ['3 days째 지속', 'persistent for days', '수일간 ongoing'],
        'High':   ['continuous for 3d', 'persistent x3 days', 'duration: days, ongoing'],
    },
    'continuous': {
        'Low':    ['끊임없이 매일', '항상 어지러움', '계속해서 지속'],
        'Medium': ['continuous, daily 지속', 'persistent 매일', 'ongoing 24h'],
        'High':   ['continuous, daily', 'persistent every day', 'ongoing 24h'],
    },
}

# ===== Trigger =====
TRIGGER_PHRASES = {
    'positional': {
        'Low':    ['누우려 할 때마다', '고개 돌릴 때만', '자세 바꿀 때 발생', '누웠다 일어날 때'],
        'Medium': ['position change 시 발생', 'head turn 시 발생', 'turning in bed 시 유발', '자세 변화 시 발생'],
        'High':   ['triggered by position change', 'positional only', 'on head turn'],
    },
    'spontaneous': {
        'Low':    ['특별한 이유 없이', '갑자기 그냥', '쉬다가도', '아무 때나'],
        'Medium': ['spontaneous onset, 유발 없이', '특별한 trigger 없이', 'no specific trigger 발생'],
        'High':   ['spontaneous onset', 'no clear trigger', 'unprovoked'],
    },
    'Valsalva': {
        'Low':    ['기침할 때마다', '재채기할 때', '힘 줄 때 발생'],
        'Medium': ['Valsalva 시 유발', '기침 시 induced', 'cough 시 발생'],
        'High':   ['Valsalva-induced', 'on coughing', 'with straining'],
    },
    'visual': {
        'Low':    ['마트 갈 때 더 심해짐', '운전할 때, TV 볼 때', '복잡한 곳에서'],
        'Medium': ['visual stim 시 악화', 'crowded place 시 worse', '마트 등 visual stim 시'],
        'High':   ['triggered by visual stim', 'on visual motion', 'crowd-triggered'],
    },
    'mixed': {
        'Low':    ['자세 변화와 시각자극 모두에서', '여러 상황에서'],
        'Medium': ['multiple triggers 있음', 'mixed positional + visual'],
        'High':   ['mixed triggers', 'multifactorial'],
    },
    'none': {
        'Low':    ['특별한 유발 없이', '유발 요인 없음'],
        'Medium': ['no specific trigger', '특별한 trigger 없음'],
        'High':   ['no specific trigger', 'unprovoked'],
    },
}

# ===== Auditory symptoms =====
HL_TRUE = {
    'Low':    ['좌측 청력저하 동반', '우측 귀가 잘 안 들림', '청력저하 호소함'],
    'Medium': ['Lt 청력저하 동반', 'Rt HL 동반', 'Lt HL 호소', '좌측 hearing loss'],
    'High':   ['Lt HL(+)', 'Rt-sided HL', 'HL+', 'hearing decreased'],
}
HL_FALSE = {
    'Low':    ['청력저하 없음', '잘 들린다고 함', '청력 변화 없음'],
    'Medium': ['HL 없음', 'hearing 정상', 'HL(-)', '청력저하 부인'],
    'High':   ['HL(-)', 'hearing OK', 'no HL'],
}

TIN_TRUE = {
    'Low':    ['이명 동반', '귀에서 윙윙 소리', '삐 소리 들림'],
    'Medium': ['Lt 이명 동반', 'Rt tinnitus 동반', 'Tin(+) 호소', '이명(+) 좌측'],
    'High':   ['Tin(+)', 'tinnitus present', 'ringing+'],
}
TIN_FALSE = {
    'Low':    ['이명 없음', '귀에서 소리는 안 들림'],
    'Medium': ['Tin 없음', 'tinnitus 부인', 'Tin(-)', '이명(-)'],
    'High':   ['Tin(-)', 'no Tin', 'tinn-'],
}

FULL_TRUE = {
    'Low':    ['좌측 이충만감 동반', '귀가 막힌 느낌'],
    'Medium': ['Lt aural fullness 동반', 'Rt EF 호소', 'fullness 동반'],
    'High':   ['Full(+)', 'EF+', 'fullness+'],
}
FULL_FALSE = {
    'Low':    ['이충만감 없음', '귀막힘 없음'],
    'Medium': ['EF 없음', 'fullness 부인', 'EF(-)'],
    'High':   ['Full(-)', 'EF-', 'no aural fullness'],
}

# ===== Migraine features =====
MF_PHRASES = {
    'headache':    {'Low': '두통 동반',         'Medium': 'HA(+) 동반',         'High': 'HA(+)'},
    'photophobia': {'Low': '광공포증 호소',     'Medium': 'photophobia 호소',   'High': 'photophobia+'},
    'phonophobia': {'Low': '음공포증',          'Medium': 'phonophobia 동반',   'High': 'phonophobia+'},
    'aura':        {'Low': '시각 aura 선행',    'Medium': 'visual aura 선행',   'High': 'visual aura+'},
}

NRF_PHRASES = {
    'diplopia':     {'Low': '복시 호소',          'Medium': 'diplopia 호소',         'High': 'diplopia+'},
    'dysarthria':   {'Low': '발음이 어눌',        'Medium': 'dysarthria 동반',       'High': 'dysarthria+'},
    'dysphagia':    {'Low': '삼키기 어려움',      'Medium': 'dysphagia 동반',        'High': 'dysphagia+'},
    'weakness':     {'Low': '한쪽 팔 위약',       'Medium': 'Rt arm weakness 동반',  'High': 'Rt-sided weakness'},
    'numbness':     {'Low': '한쪽 얼굴 저림',     'Medium': 'Lt facial numbness',    'High': 'Lt-sided numbness'},
    'severe_HA':    {'Low': '인생 최악의 두통',   'Medium': 'severe HA 동반',        'High': 'thunderclap HA'},
    'neck_pain':    {'Low': '심한 후두부 통증',   'Medium': 'severe neck pain',      'High': 'severe occipital pain'},
}

VRF_PHRASES = {
    'HTN':            {'Low': '고혈압',         'Medium': 'HTN',           'High': 'HTN'},
    'DM':             {'Low': '당뇨',           'Medium': 'DM',            'High': 'DM'},
    'AF':             {'Low': '심방세동',       'Medium': 'A.fib',         'High': 'A.fib'},
    'smoking':        {'Low': '흡연',           'Medium': 'smoker',        'High': 'current smoker'},
    'prior_stroke':   {'Low': '뇌경색 병력',    'Medium': 'prior CVA',     'High': 'prior CVA'},
    'hyperlipidemia': {'Low': '고지혈증',       'Medium': 'HLD',           'High': 'HLD'},
}

NV_TRUE = {'Low': '구역·구토 동반', 'Medium': 'N/V(+) 동반', 'High': 'N/V(+)'}
NV_FALSE = {'Low': '구역·구토 없음', 'Medium': 'N/V(-)', 'High': 'N/V(-)'}


# =============================================================================
# Per-syndrome label generators with realistic clinical co-occurrence
# =============================================================================
def pick(p_true=0.5):
    return random.random() < p_true

def maybe(value, p):
    """Return value with probability p, else 'not_mentioned'"""
    return value if random.random() < p else 'not_mentioned'


def gen_BPPV_label():
    """Triggered Episodic Vestibular Syndrome — BPPV"""
    return {
        'syndrome_category': 't-EVS',
        'onset': random.choice(['acute', 'acute', 'subacute']),
        'onset_precision': random.choice(['approximate', 'approximate', 'exact_date', 'vague']),
        'duration_per_episode': 'seconds',
        'pattern': 'episodic',
        'trigger': 'positional',
        'positional_provocation': 'pure',
        'auditory_hearing_loss': maybe(False, 0.7),
        'auditory_tinnitus': maybe(False, 0.7),
        'auditory_fullness': maybe(False, 0.5),
        'migraine_features': [],
        'neuro_red_flags': [],
        'nausea_vomiting': random.choice([True, False, False, 'not_mentioned']),
        'vascular_rf': random.sample(['HTN', 'DM', 'hyperlipidemia'], k=random.choice([0, 0, 1, 2])),
    }

def gen_Meniere_label():
    """Spontaneous Episodic — Ménière disease (classic triad)"""
    return {
        'syndrome_category': 's-EVS',
        'onset': random.choice(['subacute', 'chronic', 'chronic']),
        'onset_precision': random.choice(['approximate', 'approximate', 'vague']),
        'duration_per_episode': random.choice(['minutes', 'hours', 'hours']),
        'pattern': 'episodic',
        'trigger': 'spontaneous',
        'positional_provocation': maybe('aggravation', 0.3),
        'auditory_hearing_loss': True,  # classic
        'auditory_tinnitus': True,      # classic
        'auditory_fullness': random.choice([True, True, 'not_mentioned']),  # often noted
        'migraine_features': [],
        'neuro_red_flags': [],
        'nausea_vomiting': random.choice([True, True, False]),
        'vascular_rf': random.sample(['HTN', 'DM', 'hyperlipidemia', 'smoking'], k=random.choice([0, 1, 2])),
    }

def gen_VM_label():
    """Vestibular Migraine — episodic with migraine features"""
    features_pool = ['headache', 'photophobia', 'phonophobia', 'aura']
    n_features = random.choice([1, 2, 2, 3, 3])
    selected = random.sample(features_pool, k=n_features)
    if 'headache' not in selected and random.random() < 0.7:
        selected = ['headache'] + [f for f in selected if f != 'headache']
    # Maintain canonical order
    selected = [f for f in features_pool if f in selected]
    
    return {
        'syndrome_category': 's-EVS',
        'onset': random.choice(['subacute', 'chronic', 'chronic']),
        'onset_precision': random.choice(['approximate', 'vague']),
        'duration_per_episode': random.choice(['minutes', 'minutes', 'hours']),
        'pattern': 'episodic',
        'trigger': 'spontaneous',
        'positional_provocation': maybe('aggravation', 0.2),
        'auditory_hearing_loss': maybe(False, 0.6),
        'auditory_tinnitus': maybe(False, 0.5),
        'auditory_fullness': 'not_mentioned',
        'migraine_features': selected,
        'neuro_red_flags': [],
        'nausea_vomiting': random.choice([True, True, False]),
        'vascular_rf': random.sample(['HTN', 'DM'], k=random.choice([0, 0, 1])),
    }

def gen_VN_label():
    """Vestibular Neuritis — acute persistent, no audi/neuro signs"""
    return {
        'syndrome_category': 's-AVS',
        'onset': 'acute',
        'onset_precision': random.choice(['approximate', 'exact_date']),
        'duration_per_episode': random.choice(['days', 'days', 'continuous']),
        'pattern': 'persistent',
        'trigger': 'spontaneous',
        'positional_provocation': maybe('aggravation', 0.4),  # often aggravated by movement
        'auditory_hearing_loss': maybe(False, 0.7),
        'auditory_tinnitus': maybe(False, 0.5),
        'auditory_fullness': 'not_mentioned',
        'migraine_features': [],
        'neuro_red_flags': [],
        'nausea_vomiting': random.choice([True, True, True, False]),  # usually severe
        'vascular_rf': random.sample(['HTN', 'DM'], k=random.choice([0, 0, 1])),
    }

def gen_stroke_label():
    """s-AVS with red flags — AICA, vertebral dissection"""
    flags_pool = ['diplopia', 'dysarthria', 'dysphagia', 'weakness', 'numbness', 'severe_HA', 'neck_pain']
    is_dissection = random.random() < 0.4
    
    if is_dissection:
        flags = ['severe_HA', 'neck_pain']
        if random.random() < 0.3:
            flags.append(random.choice(['dysarthria', 'numbness']))
    else:
        # AICA / brainstem
        n_flags = random.choice([1, 2, 2, 3])
        flags = random.sample(['diplopia', 'dysarthria', 'dysphagia', 'weakness', 'numbness'], k=n_flags)
    
    flag_order = ['diplopia', 'dysarthria', 'dysphagia', 'weakness', 'numbness', 'severe_HA', 'neck_pain']
    flags = [f for f in flag_order if f in flags]
    
    # AICA may have HL (cochlear ischemia)
    has_aica_HL = (not is_dissection) and random.random() < 0.4
    
    return {
        'syndrome_category': 's-AVS',
        'onset': 'acute',
        'onset_precision': random.choice(['approximate', 'exact_date']),
        'duration_per_episode': 'continuous',
        'pattern': 'persistent',
        'trigger': 'spontaneous',
        'positional_provocation': 'not_mentioned',
        'auditory_hearing_loss': True if has_aica_HL else maybe(False, 0.5),
        'auditory_tinnitus': maybe(True, 0.3) if has_aica_HL else 'not_mentioned',
        'auditory_fullness': 'not_mentioned',
        'migraine_features': [],
        'neuro_red_flags': flags,
        'nausea_vomiting': random.choice([True, 'not_mentioned']),
        'vascular_rf': random.sample(
            ['HTN', 'DM', 'AF', 'smoking', 'prior_stroke', 'hyperlipidemia'],
            k=random.choice([2, 3, 3, 4])
        ),
    }

def gen_PPPD_label():
    """Persistent Postural-Perceptual Dizziness — chronic"""
    return {
        'syndrome_category': 'CVS',
        'onset': 'chronic',
        'onset_precision': random.choice(['approximate', 'vague']),
        'duration_per_episode': 'continuous',
        'pattern': 'chronic',
        'trigger': random.choice(['visual', 'visual', 'mixed']),
        'positional_provocation': random.choice(['aggravation', 'aggravation', 'none']),
        'auditory_hearing_loss': maybe(False, 0.6),
        'auditory_tinnitus': maybe(False, 0.4),
        'auditory_fullness': 'not_mentioned',
        'migraine_features': [],
        'neuro_red_flags': [],
        'nausea_vomiting': maybe(False, 0.4),
        'vascular_rf': random.sample(['HTN', 'DM'], k=random.choice([0, 0, 1])),
    }

def gen_unclassifiable_label():
    """Insufficient information"""
    return {
        'syndrome_category': 'unclassifiable',
        'onset': random.choice(['not_mentioned', 'not_mentioned', 'acute']),
        'onset_precision': random.choice(['vague', 'not_mentioned']),
        'duration_per_episode': 'not_mentioned',
        'pattern': 'not_mentioned',
        'trigger': random.choice(['not_mentioned', 'none']),
        'positional_provocation': 'not_mentioned',
        'auditory_hearing_loss': 'not_mentioned',
        'auditory_tinnitus': 'not_mentioned',
        'auditory_fullness': 'not_mentioned',
        'migraine_features': [],
        'neuro_red_flags': [],
        'nausea_vomiting': 'not_mentioned',
        'vascular_rf': [],
    }


LABEL_GENERATORS = {
    'BPPV': gen_BPPV_label,
    'Meniere': gen_Meniere_label,
    'VM': gen_VM_label,
    'VN': gen_VN_label,
    'stroke': gen_stroke_label,
    'PPPD': gen_PPPD_label,
    'unclassifiable': gen_unclassifiable_label,
}


# =============================================================================
# Note text generation per code-mix burden
# =============================================================================
def get_phrase(phrase_dict, value, cmb):
    """Pick a phrase from bilingual bank based on CMB stratum"""
    if isinstance(phrase_dict, dict) and value in phrase_dict:
        choices = phrase_dict[value]
        if isinstance(choices, dict):
            options = choices.get(cmb, choices.get('Medium', []))
            return random.choice(options) if options else ''
    return ''


def header_for_cmb(cmb, age, sex):
    """Patient header line"""
    if cmb == 'Low':
        return f"{age}세 {'남성' if sex == 'M' else '여성'}"
    elif cmb == 'Medium':
        return f"{age}{sex}, 어지럼으로 내원"
    else:
        return f"{age}{sex}. CC: dizziness"


def build_HPI(label, cmb):
    """Construct HPI sentence(s) from label"""
    parts = []
    
    # Onset + duration
    onset_p = get_phrase(ONSET_PHRASES, label['onset'], cmb)
    dur_p   = get_phrase(DURATION_PHRASES, label['duration_per_episode'], cmb)
    
    if cmb == 'Low':
        if onset_p:
            opening = f"{onset_p} 어지럼 호소하여 내원함."
        else:
            opening = "어지럼으로 내원하였음."
        parts.append(opening)
        if dur_p and label['duration_per_episode'] != 'not_mentioned':
            parts.append(f"{dur_p}.")
    elif cmb == 'Medium':
        # Medium: 영문 헤더는 사용하되 본문은 한글 위주
        if onset_p:
            parts.append(f"HPI: {onset_p} 어지럼 호소.")
        else:
            parts.append("HPI: 어지럼 호소.")
        if dur_p and label['duration_per_episode'] != 'not_mentioned':
            parts.append(f"{dur_p}.")
    else:  # High
        if onset_p:
            parts.append(f"HPI: {onset_p}.")
        if dur_p and label['duration_per_episode'] != 'not_mentioned':
            parts.append(f"{dur_p}.")
    
    # Trigger / positional provocation
    trig_p = get_phrase(TRIGGER_PHRASES, label['trigger'], cmb)
    if trig_p and label['trigger'] != 'not_mentioned':
        if label['positional_provocation'] == 'pure':
            if cmb == 'Low':
                parts.append(f"{trig_p}만 어지럽고 평소엔 멀쩡함.")
            elif cmb == 'Medium':
                parts.append(f"{trig_p}만 어지럼, 평소 정상.")
            else:
                parts.append(f"{trig_p} only.")
        elif label['positional_provocation'] == 'aggravation':
            if cmb == 'Low':
                parts.append(f"{trig_p}이 있고, 자세 변화 시 더 악화됨.")
            elif cmb == 'Medium':
                parts.append(f"{trig_p}, 자세 변화 시 악화.")
            else:
                parts.append(f"{trig_p}, aggravated by position.")
        else:
            parts.append(f"{trig_p}.")
    
    # Pattern (when relevant)
    if label['pattern'] == 'episodic' and label['duration_per_episode'] not in ['continuous', 'not_mentioned']:
        if cmb == 'Low':
            parts.append("발작이 반복적으로 나타남.")
        elif cmb == 'Medium':
            parts.append("발작이 반복적으로 발생.")
        else:
            parts.append("recurrent.")
    elif label['pattern'] == 'chronic':
        if cmb == 'Low':
            parts.append("매일 일정 정도 어지러움이 지속됨.")
        elif cmb == 'Medium':
            parts.append("매일 어지럼 지속.")
        else:
            parts.append("chronic, daily.")
    
    # Auditory symptoms
    aud_parts = []
    for slot, true_dict, false_dict in [
        ('auditory_hearing_loss', HL_TRUE, HL_FALSE),
        ('auditory_tinnitus', TIN_TRUE, TIN_FALSE),
        ('auditory_fullness', FULL_TRUE, FULL_FALSE),
    ]:
        v = label[slot]
        if v is True:
            aud_parts.append(true_dict[cmb] if isinstance(true_dict[cmb], str) else random.choice(true_dict[cmb]))
        elif v is False:
            aud_parts.append(false_dict[cmb] if isinstance(false_dict[cmb], str) else random.choice(false_dict[cmb]))
    
    if aud_parts:
        if cmb == 'Low':
            parts.append('. '.join(aud_parts) + '.')
        else:
            parts.append(', '.join(aud_parts) + '.')
    
    # Migraine features
    if label['migraine_features']:
        mf_parts = [MF_PHRASES[f][cmb] for f in label['migraine_features']]
        if cmb == 'Low':
            parts.append('어지럼과 함께 ' + ', '.join(mf_parts) + ' 동반.')
        elif cmb == 'Medium':
            parts.append('어지럼과 ' + ', '.join(mf_parts) + '.')
        else:
            parts.append(', '.join(mf_parts) + '.')
    
    # Neuro red flags
    if label['neuro_red_flags']:
        nrf_parts = [NRF_PHRASES[f][cmb] for f in label['neuro_red_flags']]
        if cmb == 'Low':
            parts.append(', '.join(nrf_parts) + ' 동반.')
        else:
            parts.append(', '.join(nrf_parts) + '.')
    else:
        if random.random() < 0.4:
            if cmb == 'Low':
                parts.append('신경학적 증상은 없음.')
            elif cmb == 'Medium':
                parts.append('신경학적 증상 없음.')
            else:
                parts.append('neuro(-).')
    
    # N/V
    nv = label['nausea_vomiting']
    if nv is True:
        parts.append(NV_TRUE[cmb] + '.')
    elif nv is False:
        parts.append(NV_FALSE[cmb] + '.')
    
    # PMHx — vascular RF
    if label['vascular_rf']:
        vrf_parts = [VRF_PHRASES[f][cmb] for f in label['vascular_rf']]
        if cmb == 'Low':
            parts.append('과거력: ' + ', '.join(vrf_parts) + '.')
        elif cmb == 'Medium':
            # 영문 헤더 + 한글 본문
            parts.append('PMHx: ' + ', '.join(vrf_parts) + '.')
        else:
            parts.append('PMHx: ' + ', '.join(vrf_parts) + '.')
    else:
        if random.random() < 0.5:
            if cmb == 'Low':
                parts.append('특이 기왕력 없음.')
            elif cmb == 'Medium':
                parts.append('PMHx: 특이사항 없음.')
            else:
                parts.append('PMHx: unremarkable.')
    
    return ' '.join(parts)


def generate_note(label, cmb):
    """Generate the full note text"""
    if label['syndrome_category'] == 'unclassifiable':
        # Vague but realistic short outpatient notes
        templates = {
            'Low':    [
                '어지럼으로 내원함. 자세히는 모르겠다고 하시며 가끔 어지럽다고 호소하심. 양상은 잘 표현하지 못함. 청각 증상은 잘 모르겠다고 하심.',
                '어지럼 호소. 환자분이 자세한 양상은 표현 어려워하심. 가끔 그렇다는 정도. 추가 정보 부족.',
                '평소 어지럼이 있어 내원. 빈도·양상 모두 미상. 청각·신경학적 증상도 잘 모르겠다고 하심.',
            ],
            'Medium': [
                '어지럼 주소 내원. 환자가 양상 표현 어려워함. 자세한 detail 미기재. 추가 문진 필요.',
                'CC: 어지럼. HPI: 가끔 어지럽다고 함. 양상 unclear. 청각 증상 미상.',
                '어지럼 호소 내원. 양상 표현 어려움. PMHx: 특이사항 없음. 추가 문진 예정.',
            ],
            'High':   [
                'CC: dizz. HPI: vague, insufficient detail. Pt unable to characterize. PMHx: unremarkable.',
                'Vertigo, details unclear. No further info elicited. F/U planned for full Hx.',
                'Dizz w/o further detail. Pt poor historian. To be re-evaluated next visit.',
            ],
        }
        return random.choice(templates[cmb])
    
    age = random.randint(25, 78)
    sex = random.choice(['M', 'F'])
    
    header = header_for_cmb(cmb, age, sex)
    hpi = build_HPI(label, cmb)
    
    note = f"{header}. {hpi}"
    return note


# =============================================================================
# CMB verification — measure English ratio
# =============================================================================
def english_ratio(text):
    eng_chars = len(re.findall(r'[A-Za-z]', text))
    total = len(text)
    return eng_chars / total if total > 0 else 0


def verify_cmb_assignment(text, target_cmb):
    """Adjust if English ratio doesn't match target stratum"""
    er = english_ratio(text)
    actual = 'Low' if er < 0.10 else ('Medium' if er < 0.25 else 'High')
    return actual, er


# Korean filler clauses to dilute English ratio
KOREAN_FILLERS = [
    '환자분이 이렇게 말씀하시며 호소함.',
    '추가 문진에서 이러한 양상으로 답변하심.',
    '내원 당일 외래에서 이상과 같이 호소하심.',
    '가족과 함께 내원하여 이렇게 호소함.',
    '오늘 외래 진료에서 위와 같은 양상이 확인됨.',
    '환자가 비교적 자세히 표현하며 호소하심.',
]

ENGLISH_FILLERS = [
    'F/U planned.',
    'Workup ordered.',
    'Audiogram requested.',
    'PE: TM intact.',
    'Vital signs stable.',
]


def adjust_cmb(text, target_cmb, max_iterations=8):
    """Add Korean or English fillers to nudge English ratio toward target.
    Uses each filler at most once to avoid repetition."""
    used_kor = set()
    used_eng = set()
    
    for _ in range(max_iterations):
        er = english_ratio(text)
        actual = 'Low' if er < 0.10 else ('Medium' if er < 0.25 else 'High')
        
        if actual == target_cmb:
            return text
        
        if target_cmb == 'Medium':
            if er >= 0.25:
                # Too much English — add Korean filler
                available = [f for f in KOREAN_FILLERS if f not in used_kor]
                if not available:
                    return text  # No more unique fillers
                f = random.choice(available)
                used_kor.add(f)
                text = text + ' ' + f
            elif er < 0.10:
                available = [f for f in ENGLISH_FILLERS if f not in used_eng]
                if not available:
                    return text
                f = random.choice(available)
                used_eng.add(f)
                text = text + ' ' + f
        elif target_cmb == 'Low':
            if er >= 0.10:
                available = [f for f in KOREAN_FILLERS if f not in used_kor]
                if not available:
                    return text
                f = random.choice(available)
                used_kor.add(f)
                text = text + ' ' + f
        elif target_cmb == 'High':
            if er < 0.25:
                available = [f for f in ENGLISH_FILLERS if f not in used_eng]
                if not available:
                    return text
                f = random.choice(available)
                used_eng.add(f)
                text = text + ' ' + f
    
    return text


# =============================================================================
# Main generation
# =============================================================================
def main():
    print("=" * 70)
    print("Synthetic v3 Held-Out Dataset Generator (frozen v5 evaluation)")
    print("=" * 70)
    print(f"Random seed: 20260424 (held-out v3)")
    print(f"Target N: 200")
    print()
    
    # Build syndrome × CMB matrix
    cases = []
    case_counter = 1
    
    # Plan: distribute syndromes as evenly as possible across CMB strata
    syndrome_cmb_plan = []
    for syndrome, n_total in SYNDROME_DISTRIBUTION.items():
        # Distribute n_total into Low/Medium/High roughly equally
        per_cmb = n_total // 3
        rem = n_total - per_cmb * 3
        for i, cmb in enumerate(['Low', 'Medium', 'High']):
            n = per_cmb + (1 if i < rem else 0)
            for _ in range(n):
                syndrome_cmb_plan.append((syndrome, cmb))
    
    random.shuffle(syndrome_cmb_plan)
    
    # Generate
    target_attempts = 0
    for syndrome, target_cmb in syndrome_cmb_plan:
        # Generate label
        label = LABEL_GENERATORS[syndrome]()
        
        # Generate note
        note = generate_note(label, target_cmb)
        
        # Post-process to adjust CMB ratio toward target
        note = adjust_cmb(note, target_cmb)
        
        # Final CMB check
        actual_cmb, er = verify_cmb_assignment(note, target_cmb)
        if actual_cmb != target_cmb:
            target_attempts += 1
        
        case_id = f"V{case_counter:03d}"
        cases.append({
            'case_id': case_id,
            'note_text': note,
            'diagnosis_label': syndrome,
            'target_cmb': target_cmb,
            'actual_cmb': actual_cmb,
            'eng_ratio': round(er, 4),
            'note_length': len(note),
            'gold_label': label,
        })
        case_counter += 1
    
    print(f"Generated 200 cases. CMB mismatch (post-adjust): {target_attempts}/200")
    print()
    
    # Save outputs
    
    # 1) input CSV
    import csv
    with open('synthetic_v3_holdout_input.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id', 'note_text'])
        for c in cases:
            w.writerow([c['case_id'], c['note_text']])
    print("✓ synthetic_v3_holdout_input.csv saved")
    
    # 2) gold CSV (flat)
    flat_keys = ['onset', 'onset_precision', 'duration_per_episode', 'pattern',
                 'trigger', 'positional_provocation',
                 'auditory_hearing_loss', 'auditory_tinnitus', 'auditory_fullness',
                 'migraine_features', 'neuro_red_flags',
                 'nausea_vomiting', 'vascular_rf', 'syndrome_category']
    with open('synthetic_v3_holdout_gold.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id', 'diagnosis_label', 'target_cmb', 'actual_cmb', 'eng_ratio', 'note_length'] + ['gold_' + k for k in flat_keys])
        for c in cases:
            row = [c['case_id'], c['diagnosis_label'], c['target_cmb'], c['actual_cmb'], c['eng_ratio'], c['note_length']]
            for k in flat_keys:
                v = c['gold_label'][k]
                if isinstance(v, list):
                    row.append('|'.join(v))  # pipe-separated for CSV
                else:
                    row.append(str(v))
            w.writerow(row)
    print("✓ synthetic_v3_holdout_gold.csv saved")
    
    # 3) JSONL
    with open('synthetic_v3_holdout_gold.jsonl', 'w', encoding='utf-8') as f:
        for c in cases:
            obj = {
                'case_id': c['case_id'],
                'note_text': c['note_text'],
                'diagnosis_label': c['diagnosis_label'],
                'target_cmb': c['target_cmb'],
                'actual_cmb': c['actual_cmb'],
                'eng_ratio': c['eng_ratio'],
                'note_length': c['note_length'],
                'gold_label': c['gold_label'],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print("✓ synthetic_v3_holdout_gold.jsonl saved")
    
    # 4) Summary
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("Synthetic v2 — Distribution Summary")
    summary_lines.append("=" * 70)
    summary_lines.append(f"Total: {len(cases)}")
    summary_lines.append("")
    
    # Syndrome distribution
    syn_count = Counter(c['diagnosis_label'] for c in cases)
    summary_lines.append("Syndrome distribution:")
    for s, n in sorted(syn_count.items(), key=lambda x: -x[1]):
        summary_lines.append(f"  {s:<20s}: {n:>3d}  ({100*n/len(cases):4.1f}%)")
    summary_lines.append("")
    
    # syndrome_category distribution
    cat_count = Counter(c['gold_label']['syndrome_category'] for c in cases)
    summary_lines.append("Syndrome category (5+1 classification):")
    for s in ['t-EVS', 's-EVS', 't-AVS', 's-AVS', 'CVS', 'unclassifiable']:
        n = cat_count.get(s, 0)
        summary_lines.append(f"  {s:<20s}: {n:>3d}  ({100*n/len(cases):4.1f}%)")
    summary_lines.append("")
    
    # CMB target vs actual
    summary_lines.append("CMB stratum (TARGET vs ACTUAL):")
    target_count = Counter(c['target_cmb'] for c in cases)
    actual_count = Counter(c['actual_cmb'] for c in cases)
    for cmb in ['Low', 'Medium', 'High']:
        t = target_count.get(cmb, 0)
        a = actual_count.get(cmb, 0)
        summary_lines.append(f"  {cmb:<10s} target: {t:>3d}  /  actual: {a:>3d}")
    
    # CMB × Syndrome cross-tab
    summary_lines.append("")
    summary_lines.append("CMB × Syndrome cross-tabulation:")
    cross = defaultdict(lambda: Counter())
    for c in cases:
        cross[c['diagnosis_label']][c['actual_cmb']] += 1
    summary_lines.append(f"  {'Syndrome':<20s} {'Low':>6s} {'Medium':>8s} {'High':>6s}")
    for s in SYNDROME_DISTRIBUTION:
        l = cross[s].get('Low', 0); m = cross[s].get('Medium', 0); h = cross[s].get('High', 0)
        summary_lines.append(f"  {s:<20s} {l:>6d} {m:>8d} {h:>6d}")
    
    # Note length stats
    summary_lines.append("")
    lengths = [c['note_length'] for c in cases]
    summary_lines.append("Note length characteristics:")
    summary_lines.append(f"  Min:    {min(lengths)} chars")
    summary_lines.append(f"  Max:    {max(lengths)} chars")
    summary_lines.append(f"  Mean:   {sum(lengths)/len(lengths):.0f} chars")
    summary_lines.append(f"  Median: {sorted(lengths)[len(lengths)//2]} chars")
    
    # English ratio stats
    ratios = [c['eng_ratio'] for c in cases]
    summary_lines.append("")
    summary_lines.append("English character ratio:")
    summary_lines.append(f"  Min:    {min(ratios):.2%}")
    summary_lines.append(f"  Max:    {max(ratios):.2%}")
    summary_lines.append(f"  Mean:   {sum(ratios)/len(ratios):.2%}")
    
    summary_lines.append("")
    summary_lines.append("✓ Dataset ready for Stage 1 PoC (LLM benchmark)")
    summary_lines.append("  Use synthetic_v2_input.csv as LLM input")
    summary_lines.append("  Use synthetic_v2_gold.jsonl as evaluation reference")
    
    text = '\n'.join(summary_lines)
    with open('synthetic_v2_summary.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    print("✓ synthetic_v2_summary.txt saved")
    print()
    print(text)


if __name__ == '__main__':
    main()
