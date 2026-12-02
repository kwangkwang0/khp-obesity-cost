"""notebooks/00_data_check.ipynb, 01_cleaning.ipynb 생성 (코랩·로컬 겸용)."""
import json, sys

def nb(cells):
    out = []
    for kind, src in cells:
        lines = src.strip('\n').split('\n')
        source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
        c = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == 'code':
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}

SETUP_MD = '''
## 0-1. 실행 환경 준비
코랩이면 구글 드라이브를 연결하고 깃허브 저장소를 받는다. 로컬(VSCode)이면 저장소 최상위의 `KHP_sas/` 폴더를 쓴다.
드라이브가 안 되면 아래 주석(방법 B)을 풀고 PC에서 파일을 직접 올린다.
'''
SETUP = '''
import sys, os
from pathlib import Path
import numpy as np
import pandas as pd

IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    # ===== 방법 A: 구글 드라이브 (기본) =====
    from google.colab import drive
    drive.mount('/content/drive')
    DATA_DIR = Path('/content/drive/MyDrive/파이썬 데이터 분석/KHP_sas')

    # ===== 방법 B: PC에서 직접 올리기 (필요할 때만 주석 해제) =====
    # from google.colab import files
    # import shutil
    # DATA_DIR = Path('/content/KHP_sas'); DATA_DIR.mkdir(exist_ok=True)
    # for name in files.upload():
    #     shutil.move(name, DATA_DIR / name)

    if not os.path.exists('/content/khp-obesity-cost'):
        os.system('git clone -q https://github.com/kwangkwang0/khp-obesity-cost.git /content/khp-obesity-cost')
    sys.path.append('/content/khp-obesity-cost')
else:
    DATA_DIR = Path('../KHP_sas')
    sys.path.append('..')

print(sorted(p.name for p in DATA_DIR.glob('*_ind.sas7bdat')))
'''
LOAD_MD = '''
## 0-2. 6개년 가구원 파일 불러오기
연도별 원자료를 `raw[연도]`에 저장한다. 연도는 코드북 표기(조사연도 − 1): a=2019 … f=2024. 몇 분 걸린다.
'''
LOAD = '''
FILES = {2019: 'a_ind', 2020: 'b_ind', 2021: 'c_ind',
         2022: 'd_ind', 2023: 'e_ind', 2024: 'f_ind'}
raw = {}
for y, f in FILES.items():
    raw[y] = pd.read_sas(DATA_DIR / f'{f}.sas7bdat', format='sas7bdat', encoding='utf-8')
    print(y, f, raw[y].shape)
'''

check = nb([
('markdown', '''
# 00. 데이터 확인 (전처리 전 단계)
한국의료패널 가구원(IND) 2019~2024년(코드북 기준) 6개 파일의 구조와 특수 코드를 확인한다.
- 데이터: 구글 드라이브 `파이썬 데이터 분석/KHP_sas/` 의 a_ind ~ f_ind
- 원자료는 깃허브에 올리지 않는다
'''),
('markdown', SETUP_MD), ('code', SETUP), ('markdown', LOAD_MD), ('code', LOAD),
('markdown', '''
## 1. 기본 구조 확인
연도별 행 수·변수 수·응답자 수를 보고, PIDWON 중복이 없는지(1행 = 1명) 확인한다.
→ 중복이 없어야 연도끼리 PIDWON으로 붙일 때 행이 늘어나지 않는다.
'''),
('code', '''
check = pd.DataFrame({
    '행 수': {y: len(d) for y, d in raw.items()},
    '변수 수': {y: d.shape[1] for y, d in raw.items()},
    '고유 PIDWON': {y: d['PIDWON'].nunique() for y, d in raw.items()},
    '응답자(SEX 있음)': {y: d['SEX'].notna().sum() for y, d in raw.items()},
})
check['ID 중복 없음'] = check['행 수'] == check['고유 PIDWON']
check
'''),
('markdown', '''
## 2. 분석 변수 존재 여부
쓸 변수가 6개년 모두에 있는지 확인한다. 표에 나온 변수는 일부 연도에 없으므로 연도별 분석 시 주의.
'''),
('code', '''
VARS = ['PIDWON', 'HHID', 'I_WGC', 'SEX', 'BIRTH_Y', 'H_INC_TOT', 'HEALTH_INS',
        'HT', 'WT', 'WTMG', 'P1',
        'CD1_HTN', 'CD1_DM', 'CD1_DYS', 'CD1_OAK', 'CD1_OAE',
        'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD',
        'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP', 'OUGUN', 'INGUN', 'ERGUN']
avail = pd.DataFrame({y: [v in d.columns for v in VARS] for y, d in raw.items()}, index=VARS)
avail[~avail.all(axis=1)]
'''),
('markdown', '''
## 3. 특수 코드·이상값 확인 (2024년)
- 키·몸무게: 0 이하는 모름/무응답 코드 → 결측 처리 예정
- WTMG(체중조절)·P1(운동): -9 = 모름/무응답, NaN = 19세 미만·미응답
- HEALTH_INS: 5·6 의료급여, 7 국가유공자 → 본 모델에서 제외 예정
- 질환(CD1_*): 1 = 있음, 2 = 없음, NaN = 무응답 → "없음"으로 처리하지 않음
- 본인부담금: 결측 = 미이용 → 0 처리 예정, 오른쪽 꼬리(최댓값) 확인
'''),
('code', '''
d = raw[2024]
print('■ 키·몸무게 요약')
print(d[['HT', 'WT']].describe().round(1))
print('0 이하:', ((d['HT'] <= 0) | (d['WT'] <= 0)).sum(), '명')
for v in ['WTMG', 'P1', 'HEALTH_INS', 'CD1_HTN']:
    print(f'\\n■ {v}')
    print(d[v].value_counts(dropna=False).sort_index())
'''),
('code', '''
money = ['OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']
print('■ 본인부담금(원) 요약')
print(d[money].describe().round(0))
print('\\n결측 비율:')
print(d[money].isna().mean().round(3))
'''),
])

clean = nb([
('markdown', '''
# 01. 정제 (2024년으로 단계별 확인 → 6개년 적용)
원자료에서 분석 대상만 남기고, 특수 코드·결측·극단값을 처리한다. 각 단계에서 남은 인원을 기록한다.
판단 근거는 `docs/judgments.md`, 전체 결정 목록은 `docs/decisions.md` 참고.

| 단계 | 내용 |
| --- | --- |
| 2-1 | 분석 대상 선정 (응답자 · 19세 이상 · 키·몸무게 있음) |
| 2-2 | BMI 계산과 타당성 범위(12~60) 확인 |
| 2-3 | 체중군 구분 검토 (3단계 인원) |
| 2-4 | 특수 코드·결측 처리, 질환 무응답 플래그 |
| 2-5 | 균등화 소득과 소득분위 |
| 2-6 | 본인부담금 오른쪽 꼬리 확인과 민감도용 캡 변수 |
| 2-7 | 공통 함수(`src/clean.py`)와 결과 비교 → 6개년 적용 |
'''),
('markdown', SETUP_MD), ('code', SETUP), ('markdown', LOAD_MD), ('code', LOAD),
('markdown', '''
## 2-1. 분석 대상 선정
- 응답자: 성별(SEX) 응답이 있는 사람 (가중치만 있고 응답이 없는 사람 제외)
- 성인: 만 19세 이상 (연령 = 기준연도 − 출생연도)
- 키·몸무게: 0 이하(모름/무응답 코드)는 결측 → 제외
'''),
('code', '''
YEAR = 2024
d = raw[YEAR].copy()
flow = {'원자료': len(d)}

d = d[d['SEX'].notna()].copy();                    flow['응답자'] = len(d)
d['AGE'] = YEAR - d['BIRTH_Y']
d = d[d['AGE'] >= 19].copy();                      flow['19세 이상'] = len(d)
for c in ['HT', 'WT']:
    d[c] = d[c].where(d[c] > 0)
d = d.dropna(subset=['HT', 'WT']).copy();          flow['키·몸무게 있음'] = len(d)
pd.Series(flow, name='남은 인원')
'''),
('markdown', '''
## 2-2. BMI 계산과 타당성 범위 확인
BMI = 몸무게(kg) / 키(m)². 범위 밖(12 미만, 60 초과)은 입력 오류 가능성이 커서 제외한다.
IQR 기준은 쓰지 않는다: 상한이 약 33이라 연구 대상인 고도비만이 잘려 나간다.
범위 밖 응답자는 같은 사람의 다른 연도 기록과 대조해 입력 오류인지 확인한다.
'''),
('code', '''
d['BMI'] = d['WT'] / (d['HT'] / 100) ** 2
print(d['BMI'].describe().round(2))
odd = d[~d['BMI'].between(12, 60)]
print('\\n범위 밖:', len(odd), '명')
odd[['PIDWON', 'AGE', 'SEX', 'HT', 'WT', 'BMI']]
'''),
('code', '''
# 범위 밖 응답자의 다른 연도 키·몸무게 (패널 기록 대조)
for pid in odd['PIDWON']:
    hist = pd.DataFrame({y: r.loc[r['PIDWON'] == pid, ['HT', 'WT']].squeeze()
                         for y, r in raw.items() if (r['PIDWON'] == pid).any()}).T
    print('PIDWON', int(pid)); print(hist, '\\n')

d = d[d['BMI'].between(12, 60)].copy();            flow['BMI 타당성 범위'] = len(d)
'''),
('markdown', '''
## 2-3. 체중군 구분 검토
대한비만학회 기준. 고도비만을 2단계(30–34.9)와 3단계(35+)로 나눌 수 있는지 인원을 본다.
각 군 최소 100명 정도가 있어야 회귀계수가 안정적이다 → 부족하면 "고도비만(30+)"으로 합친다.
'''),
('code', '''
bins6 = [0, 18.5, 23, 25, 30, 35, 100]
labels6 = ['저체중', '정상', '비만전단계', '1단계', '2단계', '3단계']
d['체중군_6'] = pd.cut(d['BMI'], bins=bins6, labels=labels6, right=False)
print(d.groupby('체중군_6', observed=True).agg(인원=('PIDWON', 'count'), 평균연령=('AGE', 'mean')).round(1))

# 분석용 5개 군 (3단계 인원 부족으로 30 이상 합침)
d['체중군'] = pd.cut(d['BMI'], bins=[0, 18.5, 23, 25, 30, 100],
                   labels=['저체중', '정상', '비만전단계', '1단계비만', '고도비만(30+)'], right=False)
d['체중군'].value_counts().sort_index()
'''),
('markdown', '''
## 2-4. 특수 코드·결측 처리, 질환 무응답 플래그
- 체중조절(WTMG)·운동(P1)·소득(H_INC_TOT): 음수(-9 모름/무응답) → 결측
- 질환(CD1_*): 1 → 1(있음), 2 → 0(없음), 무응답 → 결측 유지 ("없음"으로 처리하지 않음)
- 질환 무응답 플래그: 본 모델은 질환을 통제하지 않으므로(매개변수) 무응답자도 포함, 질환 분석에서만 제외
- 의료이용 건수·본인부담금: 결측 = 미이용 → 0
'''),
('code', '''
for c in ['WTMG', 'P1', 'H_INC_TOT']:
    d[c] = d[c].where(d[c] >= 0)

DISEASES = ['CD1_HTN', 'CD1_DM', 'CD1_DYS', 'CD1_OAK', 'CD1_OAE',
            'CD1_AP', 'CD1_MI', 'CD1_CH', 'CD1_CI', 'CD1_CRD']
DISEASES = [c for c in DISEASES if c in d.columns]
for c in DISEASES:
    d[c] = d[c].map({1: 1, 2: 0})
d['질환_무응답'] = d[DISEASES].isna().any(axis=1).astype(int)

MED = ['OUGUN', 'INGUN', 'ERGUN', 'OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']
d[MED] = d[MED].fillna(0).clip(lower=0)
d['총본인부담금'] = d[['OUOOP_1', 'OUOOP_2', 'INOOP', 'EROOP']].sum(axis=1)

print(f"질환 무응답: {d['질환_무응답'].sum()}명 ({d['질환_무응답'].mean():.1%})")
d.groupby('질환_무응답').agg(인원=('PIDWON', 'count'), 평균연령=('AGE', 'mean'),
                          평균BMI=('BMI', 'mean'), 본인부담_중앙값=('총본인부담금', 'median')).round(1)
'''),
('markdown', '''
## 2-5. 균등화 소득과 소득분위
균등화 소득 = 가구 총소득 / √가구원 수 (OECD 방식). 가구원 수는 미성년자를 포함한 같은 해 응답 가구원 수.
5분위로 나눠 통제변수로 쓴다. (주의: 소득은 전년도 소득)
'''),
('code', '''
hh_size = raw[YEAR][raw[YEAR]['SEX'].notna()].groupby('HHID')['PIDWON'].count()
d['가구원수'] = d['HHID'].map(hh_size)
d['균등화소득'] = d['H_INC_TOT'] / np.sqrt(d['가구원수'])
d['소득분위'] = pd.qcut(d['균등화소득'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5])

print(d['가구원수'].value_counts().sort_index())
d.groupby('소득분위', observed=True)['균등화소득'].agg(['count', 'min', 'max']).round(0)
'''),
('markdown', '''
## 2-6. 본인부담금 오른쪽 꼬리 확인과 민감도용 캡 변수
상위 1%가 입원 이력으로 설명되는지 본다. 설명되면 실제 값이므로 삭제하지 않는다.
외래만으로 고액인 경우도 치과·비급여·고가약으로 가능하므로 횟수 기준으로 자르지 않는다.
대신 99번째 백분위수로 캡핑한 변수를 만들어 모델링 단계에서 결론이 유지되는지 확인한다(민감도 분석).
'''),
('code', '''
cap = d['총본인부담금'].quantile(0.99)
top = d[d['총본인부담금'] >= cap]
print(f'상위 1% 기준: {cap:,.0f}원 이상 ({len(top)}명)')
print(f'상위 1% 중 입원 이력: {(top["INGUN"] > 0).mean():.1%}  /  전체: {(d["INGUN"] > 0).mean():.1%}')
print(f'최댓값: {d["총본인부담금"].max():,.0f}원')

d['총본인부담금_캡'] = d['총본인부담금'].clip(upper=cap)
d['외래_1회당'] = (d['OUOOP_1'] + d['OUOOP_2']) / d['OUGUN'].replace(0, np.nan)

# 입원·응급 없이 외래만으로 상위 1%인 사람
top[(top['INGUN'] == 0) & (top['ERGUN'] == 0)][['AGE', 'OUGUN', 'OUOOP_1', 'OUOOP_2', '총본인부담금']] \\
    .sort_values('총본인부담금', ascending=False).head(10)
'''),
('markdown', '''
## 2-7. 공통 함수와 결과 비교 → 6개년 적용
위 단계는 `src/clean.py`의 `clean_khp()`에 같은 내용으로 들어 있다. 인원과 소득분위가 같으면 6개년에 함수를 그대로 적용한다.
'''),
('code', '''
from src.clean import clean_khp

c24 = clean_khp(raw[2024], 2024)
print('단계별 인원:', len(d), '/ 함수 인원:', len(c24), '/ 일치:', len(d) == len(c24))
print('소득분위 분포 일치:', (d['소득분위'].value_counts().sort_index().values
                        == c24['소득분위'].value_counts().sort_index().values).all())
pd.Series(flow, name='2024년 남은 인원')
'''),
('code', '''
clean = {y: clean_khp(r, y) for y, r in raw.items()}
pd.DataFrame({y: {'성인 분석 대상': len(c),
                  '의료급여 등 제외 후(본 모델)': (c['의료급여'] == 0).sum(),
                  '질환 무응답': c['질환_무응답'].sum()} for y, c in clean.items()}).T
'''),
('markdown', '''
## 정제 결과 요약
아래 셀을 실행하면 이번 실행 결과의 숫자로 요약이 자동으로 채워진다.
'''),
('code', '''
from IPython.display import Markdown, display

n_bmi_out = flow['키·몸무게 있음'] - flow['BMI 타당성 범위']
n_stage3 = int((d['체중군_6'] == '3단계').sum())
n_med_ok = int((d['HEALTH_INS'].isin([1, 2, 3, 4])).sum())
top_in = (top['INGUN'] > 0).mean()
all_in = (d['INGUN'] > 0).mean()
years = ' · '.join(f"{y}년 {len(c):,}명" for y, c in clean.items())

summary = f"""
### 정제 결과 요약 ({YEAR}년 기준)
- **분석 대상:** 원자료 {flow['원자료']:,}명 → 응답자 {flow['응답자']:,}명 → 19세 이상 {flow['19세 이상']:,}명
  → 키·몸무게 있음 {flow['키·몸무게 있음']:,}명 → BMI 타당성 범위 {flow['BMI 타당성 범위']:,}명 (최종)
- **본 모델 대상:** 의료급여·국가유공자 제외 후 {n_med_ok:,}명
- **BMI 이상값:** 범위(12~60) 밖 {n_bmi_out}명 제외. 175cm·35kg(BMI 11.4) 응답자는 2021년 64kg 응답과 맞지 않아 입력 오류로 판단
- **체중군:** 3단계(35+) {n_stage3}명으로 적어 30 이상을 "고도비만(30+)"으로 합쳐 5개 군 사용
- **본인부담금 꼬리:** 상위 1%(≥ {cap:,.0f}원, {len(top)}명) 중 입원 이력 {top_in:.1%}, 전체 {all_in:.1%}
  → 실제 값으로 보고 유지, 99% 캡 변수로 민감도 분석 예정
- **질환 무응답:** {d['질환_무응답'].sum():,}명 ({d['질환_무응답'].mean():.1%}) → 질환 분석에서만 제외
- **6개년 분석 대상:** {years}
"""
display(Markdown(summary))
'''),
])

json.dump(check, open(sys.argv[1] + '/00_data_check.ipynb', 'w'), ensure_ascii=False, indent=1)
json.dump(clean, open(sys.argv[1] + '/01_cleaning.ipynb', 'w'), ensure_ascii=False, indent=1)
