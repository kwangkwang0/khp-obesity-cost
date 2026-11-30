"""한국의료패널(KHP) 가구원(IND) 연간데이터 공통 전처리.

팀원 v1 노트북(notebooks/01_preprocess_eda_v1.ipynb)의 clean_khp()를 그대로 옮김.
알려진 수정 필요 사항은 docs/review_v1.md 참고.
"""
import numpy as np
import pandas as pd

# 1. 2019~2024년 공통 확정 변수 리스트 (28개)
common_cols = [
    'PIDWON', 'HHID', 'I_WGC',
    'SEX', 'BIRTH_Y', 'EDU', 'H_INC_TOT', 'HEALTH_INS', 'I_PHI1_YN',
    'HT', 'WT', 'WTMG',
    'CD1_HTN', 'CD1_DM', 'CD1_OAK', 'CD1_OAE',
    'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD',
    'OUGUN', 'INGUN', 'ERGUN',
    'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP'
]

# 6개년 공통 비만 합병증 9종
common_diseases = [
    'CD1_HTN', 'CD1_DM', 'CD1_OAK', 'CD1_OAE',
    'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD'
]

med_cols = ['OUGUN', 'INGUN', 'ERGUN', 'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']

# 2. 6개년 공통 전처리 함수 정의
def clean_khp(df, year):
    # 2024년이면 고지혈증(CD1_DYS)도 함께 추출
    use_cols = common_cols + ['CD1_DYS'] if 'CD1_DYS' in df.columns else common_cols
    sub = df.loc[df['I_WGC'].notna(), use_cols]
    
    # 만 19세 이상 성인만 필터링 (성인 BMI 기준 적용 및 사망·미응답자 제거)
    sub = sub[sub['BIRTH_Y'].notna() & ((year - sub['BIRTH_Y']) >= 19)]
    sub['YEAR'] = year
    sub['AGE'] = year - sub['BIRTH_Y']
    
    # 키(HT), 몸무게(WT) 특수 결측치(-9 등 0 이하) 제거
    sub['HT'] = np.where(sub['HT'] <= 0, np.nan, sub['HT'])
    sub['WT'] = np.where(sub['WT'] <= 0, np.nan, sub['WT'])
    sub = sub.dropna(subset=['HT', 'WT'])
    
    # 체중조절 노력(WTMG) 및 가구소득 음수 특수코드 결측 처리
    sub['WTMG'] = np.where(sub['WTMG'] < 0, np.nan, sub['WTMG'])
    sub['H_INC_TOT'] = np.where(sub['H_INC_TOT'] < 0, np.nan, sub['H_INC_TOT'])
    
    # 의료이용 건수·본인부담금 결측치(미이용)는 0으로 채우기
    sub[med_cols] = sub[med_cols].fillna(0)
    for c in med_cols:
        sub[c] = np.where(sub[c] < 0, 0, sub[c])
        
    # 파생변수 ①: BMI 및 대한비만학회 성인 체중군 분류
    sub['BMI'] = sub['WT'] / ((sub['HT'] / 100) ** 2)
    sub['체중군'] = pd.cut(
        sub['BMI'],
        bins=[0, 18.5, 23, 25, 30, 100],
        labels=['저체중', '정상', '비만전단계', '1단계비만', '고도비만(30+)'],
        right=False
    )
    sub['비만여부'] = np.where(sub['BMI'] >= 25, 1, 0)
    
    # 파생변수 ②: 공통 합병증 9종 이진화 및 합산
    for d in common_diseases:
        sub[d] = np.where(sub[d] == 1, 1, 0)
    sub['복합만성질환_수'] = sub[common_diseases].sum(axis=1)
    
    # 2024년 전용 고지혈증 포함 10종 합산
    if 'CD1_DYS' in sub.columns:
        sub['CD1_DYS'] = np.where(sub['CD1_DYS'] == 1, 1, 0)
        sub['복합만성질환_10종'] = sub['복합만성질환_수'] + sub['CD1_DYS']
    
    # 파생변수 ③: 연간 총 본인부담 의료비(원) 및 총 의료이용 건수
    sub['총본인부담금'] = sub['OUOOP_1'] + sub['OUOOP_2'] + sub['INOOP'] + sub['EROOP']
    sub['총의료이용건수'] = sub['OUGUN'] + sub['INGUN'] + sub['ERGUN']
    
    return sub
