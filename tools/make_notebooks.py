"""notebooks/02, 03 생성 스크립트 (셀 내용을 한곳에서 관리)."""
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
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

SETUP = '''
import sys
sys.path.append('..')
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from src.clean import load_ind, clean_khp, make_pairs, BMI_LABELS

plt.rcParams['font.family'] = 'Malgun Gothic'   # macOS: 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
DATA_DIR = '../KHP_sas'
'''

main = nb([
('markdown', '''
# 02. 본 모델 — 비만 초과의료비 추정 (Gamma GLM)

- 대상: 2024년(코드북 기준, `f_ind`) 만 19세 이상, 건강보험 가입자 (의료급여·국가유공자 제외)
- 종속변수: 연간 본인부담금(원) = 외래 + 약국 + 입원 + 응급 수납금액
- 핵심 설명변수: 체중군 (기준: 정상, BMI 18.5–22.9)
- 통제변수: 연령, 성별, 소득 5분위
- 모형: Gamma GLM(log 링크), 비교용 OLS
- 산출: exp(계수) = 정상 대비 의료비 배수 / 평균 한계효과 = 1인당 초과 본인부담금(원) → 공단부담 역추산
'''),
('code', SETUP),
('code', '''
df = clean_khp(load_ind(2024, DATA_DIR), 2024)
df = df[df['의료급여'] == 0].copy()
df['체중군'] = df['체중군'].astype(str)
print(df.shape)
print(df['체중군'].value_counts().reindex(BMI_LABELS))
print('본인부담금 0원 비율: {:.2%}'.format((df['총본인부담금'] == 0).mean()))
'''),
('markdown', '''
## 1. Gamma GLM (log 링크)

0원 비율이 낮으면(예: 5% 미만) 0원을 제외하고 Gamma GLM을 쓴다. 높으면 아래 Tweedie 셀을 본 결과로 쓴다.
'''),
('code', '''
FORMULA = '총본인부담금 ~ C(체중군, Treatment("정상")) + AGE + C(SEX) + C(소득분위)'

pos = df[df['총본인부담금'] > 0].copy()
glm = smf.glm(FORMULA, data=pos, family=sm.families.Gamma(link=sm.families.links.Log())).fit(cov_type='HC1')
print(glm.summary())
'''),
('code', '''
# 체중군 계수 → 배수(정상 대비)와 95% 신뢰구간
coef = glm.params.filter(like='체중군')
ci = glm.conf_int().loc[coef.index]
ratio = pd.DataFrame({'배수': np.exp(coef), '하한': np.exp(ci[0]), '상한': np.exp(ci[1]),
                      'p값': glm.pvalues[coef.index]})
ratio.index = [i.split('T.')[-1].rstrip(']') for i in ratio.index]
ratio.round(3)
'''),
('markdown', '''
## 2. 평균 한계효과: 1인당 초과 본인부담금(원)

모든 사람을 "정상"이라고 놓고 예측한 의료비와, 각 체중군이라고 놓고 예측한 의료비의 평균 차이.
'''),
('code', '''
base = glm.predict(pos.assign(체중군='정상')).mean()
ame = {g: glm.predict(pos.assign(체중군=g)).mean() - base for g in BMI_LABELS if g != '정상'}
ame = pd.Series(ame, name='초과본인부담금(원)').round(0)
ame
'''),
('markdown', '''
## 3. 공단부담 역추산 (민감도 분석)

공단부담 = 본인부담 × r / (1 − r). r = 건강보험 보장률 (2024년 64.9%, 국민건강보험공단 진료비 실태조사). 보수·낙관 시나리오로 60%, 70%.
'''),
('code', '''
rates = {'보수(60%)': 0.60, '기본(64.9%)': 0.649, '낙관(70%)': 0.70}
gongdan = pd.DataFrame({k: ame * r / (1 - r) for k, r in rates.items()}).round(0)
gongdan.index.name = '체중군'
gongdan.to_csv('../results/table_excess_gongdan_2024.csv', encoding='utf-8-sig')
gongdan
'''),
('markdown', '''
## 4. 견고성 확인: OLS · Tweedie

방향이 Gamma GLM과 같으면 "모형을 바꿔도 결론이 같다".
'''),
('code', '''
ols = smf.ols(FORMULA, data=df).fit(cov_type='HC1')
tw = smf.glm(FORMULA, data=df,
             family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())).fit(cov_type='HC1')

compare = pd.DataFrame({
    'OLS 초과액(원)': ols.params.filter(like='체중군'),
    'Tweedie 배수': np.exp(tw.params.filter(like='체중군')),
    'Gamma 배수': np.exp(glm.params.filter(like='체중군')),
})
compare.index = [i.split('T.')[-1].rstrip(']') for i in compare.index]
compare.round(3)
'''),
('markdown', '''
## 5. 연결 고리: 체중군과 주요 질환 (로지스틱 회귀)

"비만 → 질환 → 의료비" 경로를 보여준다. exp(계수) = 오즈비.
'''),
('code', '''
rows = []
for d, name in [('CD1_HTN', '고혈압'), ('CD1_DM', '당뇨병'), ('CD1_DYS', '고지혈증'), ('CD1_OAK', '무릎관절증')]:
    if d not in df.columns:
        continue
    sub = df.dropna(subset=[d])
    m = smf.logit(f'{d} ~ C(체중군, Treatment("정상")) + AGE + C(SEX) + C(소득분위)', data=sub).fit(disp=0)
    orr = np.exp(m.params.filter(like='체중군'))
    orr.index = [i.split('T.')[-1].rstrip(']') for i in orr.index]
    rows.append(orr.rename(name))
odds = pd.DataFrame(rows).round(2)
odds.to_csv('../results/table_odds_ratio_2024.csv', encoding='utf-8-sig')
odds
'''),
('code', '''
# 발표용 그림: 체중군별 1인당 초과 공단부담금 (기본 r = 64.9%)
fig, ax = plt.subplots(figsize=(7, 4))
plot_df = gongdan['기본(64.9%)'].reindex([g for g in BMI_LABELS if g != '정상']) / 10000
sns.barplot(x=plot_df.index, y=plot_df.values, color='#2557c7', ax=ax)
ax.axhline(0, color='grey', lw=0.8)
ax.set_ylabel('정상체중 대비 1인당 연간 초과 공단부담 (만 원)')
ax.set_xlabel('')
ax.set_title('체중군별 초과 공단부담금 추정 (연령·성별·소득 통제, Gamma GLM)')
plt.tight_layout()
plt.savefig('../results/fig4_excess_gongdan.png', dpi=300)
plt.show()
'''),
])

effort = nb([
('markdown', '''
# 03. 보조 A — 비만은 의지의 문제인가? (감량 노력의 1년 후 효과)

- 대상: 전년도 BMI 25 이상 성인, 연속된 두 해 5쌍(2019→2020 … 2023→2024)을 쌓음
- 종속변수: ① 1년 후 BMI 변화량 ② 비만 탈출(다음 해 BMI < 25)
- 설명변수: 전년도 감량 노력(WTMG=1), 규칙적 운동(P1=1)
- 통제변수: 연령, 성별, 전년도 BMI, 구간(연도쌍)
- 같은 사람이 여러 쌍에 들어가므로 PIDWON 클러스터 표준오차 사용
- 결과는 미리 정하지 않고 나온 대로 해석한다 (docs/decisions.md)
'''),
('code', SETUP),
('code', '''
clean = {y: clean_khp(load_ind(y, DATA_DIR), y) for y in range(2019, 2025)}
pairs = make_pairs(clean)
ob = pairs[pairs['BMI_전년'] >= 25].dropna(subset=['감량노력_전년']).copy()
ob['비만탈출'] = (ob['BMI_당해'] < 25).astype(int)
ob['정상복귀'] = (ob['BMI_당해'] < 23).astype(int)
print(len(ob), '건 /', ob['PIDWON'].nunique(), '명')
'''),
('markdown', '## 1. 노력한 사람 vs 노력하지 않은 사람 (비교 집단 포함)'),
('code', '''
ob['노력'] = ob['감량노력_전년'].map({1: '감량 노력함', 0: '노력 안 함'})
summary = ob.groupby('노력').agg(
    건수=('PIDWON', 'count'),
    평균_BMI변화=('BMI_변화', 'mean'),
    비만탈출률=('비만탈출', 'mean'),
    정상복귀률=('정상복귀', 'mean'),
)
summary[['비만탈출률', '정상복귀률']] *= 100
summary.round(3)
'''),
('markdown', '## 2. 회귀분석 (PIDWON 클러스터 표준오차)'),
('code', '''
cols = ['BMI_변화', '비만탈출', '감량노력_전년', '규칙운동_전년', 'AGE_전년', 'SEX_전년', 'BMI_전년', '구간', 'PIDWON']
reg = ob.dropna(subset=cols).copy()
groups = reg['PIDWON']

m1 = smf.ols('BMI_변화 ~ 감량노력_전년 + 규칙운동_전년 + AGE_전년 + C(SEX_전년) + BMI_전년 + C(구간)',
             data=reg).fit(cov_type='cluster', cov_kwds={'groups': groups})
m2 = smf.logit('비만탈출 ~ 감량노력_전년 + 규칙운동_전년 + AGE_전년 + C(SEX_전년) + BMI_전년 + C(구간)',
               data=reg).fit(disp=0, cov_type='cluster', cov_kwds={'groups': groups})

res = pd.DataFrame({
    'ΔBMI 계수': m1.params[['감량노력_전년', '규칙운동_전년']],
    'ΔBMI p값': m1.pvalues[['감량노력_전년', '규칙운동_전년']],
    '탈출 오즈비': np.exp(m2.params[['감량노력_전년', '규칙운동_전년']]),
    '탈출 p값': m2.pvalues[['감량노력_전년', '규칙운동_전년']],
})
res.to_csv('../results/table_effort_effect.csv', encoding='utf-8-sig')
res.round(4)
'''),
('markdown', '''
## 3. 해석 가이드

- ΔBMI 계수: 노력한 사람이 안 한 사람보다 1년 동안 BMI가 몇 점 더 변했는가 (음수 = 더 빠짐)
- 계수가 유의하더라도 크기가 작으면(예: −0.2) "통계적으로는 효과가 있지만 비만 단계를 바꿀 만큼은 아니다"
- 비만에서 벗어나는 데 필요한 감소폭(BMI 25 이상 → 25 미만)과 비교해서 제시
'''),
('code', '''
# 짝별(구간별) 결과가 일관적인지 확인
by_pair = []
for g, d in reg.groupby('구간'):
    m = smf.ols('BMI_변화 ~ 감량노력_전년 + 규칙운동_전년 + AGE_전년 + C(SEX_전년) + BMI_전년', data=d).fit(cov_type='HC1')
    ci = m.conf_int().loc['감량노력_전년']
    by_pair.append({'구간': g, '계수': m.params['감량노력_전년'], '하한': ci[0], '상한': ci[1]})
by_pair = pd.DataFrame(by_pair)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.errorbar(by_pair['계수'], by_pair['구간'], xerr=[by_pair['계수'] - by_pair['하한'], by_pair['상한'] - by_pair['계수']],
            fmt='o', color='#2557c7', capsize=4)
ax.axvline(0, color='grey', lw=0.8)
ax.set_xlabel('감량 노력의 1년 후 BMI 변화 효과 (95% CI)')
ax.set_title('연도쌍별 감량 노력 효과')
plt.tight_layout()
plt.savefig('../results/fig5_effort_by_pair.png', dpi=300)
plt.show()
'''),
])

json.dump(main, open(sys.argv[1] + '/02_main_model_glm.ipynb', 'w'), ensure_ascii=False, indent=1)
json.dump(effort, open(sys.argv[1] + '/03_aux_effort_panel.ipynb', 'w'), ensure_ascii=False, indent=1)
