"""한국의료패널(KHP) 가구원(IND) 연간데이터 공통 전처리 (v2).

v1(팀원, notebooks/01_preprocess_eda_v1.ipynb)의 clean_khp()를 바탕으로 docs/review_v1.md 지적 사항을 반영.

v1 대비 변경점
- 질환 결측을 0(없음)으로 바꾸지 않고 NaN으로 유지 → 가짜 신규 발생 방지
- 응답자 판정을 I_WGC(원표본 가중치) 대신 응답값 존재(SEX)로 → 2024년 추가표본 4,599명 포함
  (원표본 가중치가 필요한 분석은 keep_new_sample=False)
- 파생변수 추가: 의료급여 여부, 소득 5분위, 감량노력·규칙적 운동 더미, log 본인부담금
- 모든 단계에서 .copy() 사용 (SettingWithCopyWarning 제거)
- (12/02) BMI 타당성 범위 12~60 밖 제외, 질환 무응답 플래그, 균등화 소득(가구총소득/√가구원수) 5분위, 99% 캡 본인부담금

연도 표기는 코드북(연간데이터 기준연도)을 따름: a=2019 … f=2024.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FILE_BY_YEAR = {2019: 'a_ind', 2020: 'b_ind', 2021: 'c_ind',
                2022: 'd_ind', 2023: 'e_ind', 2024: 'f_ind'}

COMMON_COLS = [
    'PIDWON', 'HHID', 'I_WGC',
    'SEX', 'BIRTH_Y', 'EDU', 'H_INC_TOT', 'HEALTH_INS', 'I_PHI1_YN',
    'HT', 'WT', 'WTMG', 'P1',
    'CD1_HTN', 'CD1_DM', 'CD1_DYS', 'CD1_OAK', 'CD1_OAE',
    'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD',
    'OUGUN', 'INGUN', 'ERGUN',
    'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP',
]

# 6개년 공통 비만 관련 질환 9종 (고지혈증 CD1_DYS는 있는 해만 10종에 추가)
DISEASES_9 = ['CD1_HTN', 'CD1_DM', 'CD1_OAK', 'CD1_OAE',
              'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD']
DISEASE_NAMES = {
    'CD1_HTN': '고혈압', 'CD1_DM': '당뇨병', 'CD1_DYS': '고지혈증',
    'CD1_OAK': '무릎관절증', 'CD1_OAE': '기타 퇴행성관절염', 'CD1_AP': '협심증',
    'CD1_MI': '심근경색', 'CD1_CH': '뇌출혈', 'CD1_CI': '뇌경색', 'CD1_CRD': '만성신부전증',
}
MED_COLS = ['OUGUN', 'INGUN', 'ERGUN', 'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']

# 대한비만학회 기준. 30 이상은 표본이 적어 하나로 합침 (docs/decisions.md)
BMI_BINS = [0, 18.5, 23, 25, 30, 100]
BMI_LABELS = ['저체중', '정상', '비만전단계', '1단계비만', '고도비만(30+)']

# BMI 타당성 범위 (IQR 아님: 고도비만이 연구 대상이라 분포 기준으로 자르지 않음)
BMI_VALID = (12, 60)

# HEALTH_INS 코드 (코드북): 1~4 건강보험, 5·6 의료급여, 7 국가유공자, 8 미가입
HEALTH_INS_NHI = [1, 2, 3, 4]


def load_ind(year, data_dir='../KHP_sas'):
    """연도(코드북 기준)의 가구원 파일을 불러온다."""
    path = Path(data_dir) / f'{FILE_BY_YEAR[year]}.sas7bdat'
    return pd.read_sas(path, format='sas7bdat', encoding='utf-8')


def clean_khp(df, year, keep_new_sample=True):
    """성인 분석용 데이터 프레임을 만든다.

    keep_new_sample=False 이면 원표본 가중치(I_WGC)가 있는 사람만 남긴다(v1과 같은 기준).
    """
    use_cols = [c for c in COMMON_COLS if c in df.columns]
    sub = df[use_cols].copy()

    # 가구원 수: 미성년자 포함 전체 응답 가구원 (성인 필터 전에 계산)
    hh_size = df[df['SEX'].notna()].groupby('HHID')['PIDWON'].count()

    # 응답자: 응답값이 있는 사람 (가중치만 있고 응답이 없는 사람 제외)
    sub = sub[sub['SEX'].notna()].copy()
    if not keep_new_sample:
        sub = sub[sub['I_WGC'].notna()].copy()

    # 만 19세 이상 성인
    sub['YEAR'] = year
    sub['AGE'] = year - sub['BIRTH_Y']
    sub = sub[sub['AGE'] >= 19].copy()

    # 키·몸무게: 0 이하(-9 모름/무응답 등)는 결측 → 제외
    for c in ['HT', 'WT']:
        sub[c] = sub[c].where(sub[c] > 0)
    sub = sub.dropna(subset=['HT', 'WT']).copy()

    # 특수코드(음수) 결측 처리
    for c in ['WTMG', 'P1', 'H_INC_TOT']:
        if c in sub.columns:
            sub[c] = sub[c].where(sub[c] >= 0)

    # 의료이용 결측 = 미이용 → 0
    sub[MED_COLS] = sub[MED_COLS].fillna(0).clip(lower=0)

    # 파생 ①: BMI, 체중군
    sub['BMI'] = sub['WT'] / (sub['HT'] / 100) ** 2
    sub = sub[sub['BMI'].between(*BMI_VALID)].copy()
    sub['체중군'] = pd.cut(sub['BMI'], bins=BMI_BINS, labels=BMI_LABELS, right=False)
    sub['비만여부'] = (sub['BMI'] >= 25).astype(int)

    # 파생 ②: 질환 1/0, 결측은 NaN 유지 (v1은 0으로 처리했음)
    diseases = DISEASES_9 + (['CD1_DYS'] if 'CD1_DYS' in sub.columns else [])
    for d in diseases:
        sub[d] = sub[d].map({1: 1, 2: 0})
    sub['질환_무응답'] = sub[diseases].isna().any(axis=1).astype(int)
    sub['복합만성질환_수'] = sub[DISEASES_9].sum(axis=1, min_count=len(DISEASES_9))
    if 'CD1_DYS' in sub.columns:
        sub['복합만성질환_10종'] = sub['복합만성질환_수'] + sub['CD1_DYS']

    # 파생 ③: 본인부담금(원), 의료이용 건수
    sub['총본인부담금'] = sub[['OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']].sum(axis=1)
    sub['log_본인부담금'] = np.log1p(sub['총본인부담금'])
    sub['총본인부담금_캡'] = sub['총본인부담금'].clip(upper=sub['총본인부담금'].quantile(0.99))
    sub['총의료이용건수'] = sub[['OUGUN', 'INGUN', 'ERGUN']].sum(axis=1)

    # 파생 ④: 통제·보조 변수
    sub['의료급여'] = (~sub['HEALTH_INS'].isin(HEALTH_INS_NHI)).astype(int)
    sub['가구원수'] = sub['HHID'].map(hh_size)
    sub['균등화소득'] = sub['H_INC_TOT'] / np.sqrt(sub['가구원수'])
    sub['소득분위'] = pd.qcut(sub['균등화소득'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])
    sub['감량노력'] = np.where(sub['WTMG'].isna(), np.nan, (sub['WTMG'] == 1).astype(float))
    if 'P1' in sub.columns:
        sub['규칙운동'] = sub['P1'].map({1: 1, 2: 0})
    sub['연령대'] = pd.cut(sub['AGE'], bins=[18, 39, 64, 150],
                        labels=['청년층(19~39세)', '중장년층(40~64세)', '노년층(65세+)'])
    return sub


def make_pairs(clean_by_year):
    """연속된 두 해를 PIDWON으로 묶어 쌓는다. 같은 사람이 여러 쌍에 들어가므로
    회귀 시 PIDWON 클러스터 표준오차를 쓴다."""
    years = sorted(clean_by_year)
    pairs = []
    for y0, y1 in zip(years[:-1], years[1:]):
        m = pd.merge(clean_by_year[y0], clean_by_year[y1], on='PIDWON',
                     how='inner', suffixes=('_전년', '_당해'))
        m['구간'] = f'{y0}->{y1}'
        m['BMI_변화'] = m['BMI_당해'] - m['BMI_전년']
        m['질환수_변화'] = m['복합만성질환_수_당해'] - m['복합만성질환_수_전년']
        m['의료비_변화'] = m['총본인부담금_당해'] - m['총본인부담금_전년']
        pairs.append(m)
    return pd.concat(pairs, ignore_index=True)
