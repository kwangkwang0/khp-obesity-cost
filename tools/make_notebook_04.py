"""notebooks/04_main_model_extended.ipynb 생성."""
import json, sys, re

src = open('tools/make_notebooks_prep.py', encoding='utf-8').read()
head = src.split("check = nb(")[0]
g = {}
exec(head, g)
nb, SETUP_MD, SETUP, LOAD_MD, LOAD = g['nb'], g['SETUP_MD'], g['SETUP'], g['LOAD_MD'], g['LOAD']

cells = [
('markdown', '''
# 04. 본 모델 보강 — 6개년 통합 · 연령 통제 강화 · 민감도 · 질환 오즈비

실행 전에 정한 기준 (docs/decisions.md, 결과를 보고 바꾸지 않는다)
| 분석 | 본 결과 | 이유 |
| --- | --- | --- |
| 의료비 (Gamma GLM) | **6개년 통합** (연도 더미 + PIDWON 클러스터 표준오차) | 작은 효과(6~7%)를 큰 편차 속에서 확인하려면 검정력이 필요. 2024년 단년은 비교용 |
| 질환 오즈비 | **2024년 단년** | 효과가 커서 1년치로 충분, 고지혈증이 2024년에만 있음 |

- 연령은 10세 단위 범주로 통제 (의료비는 고령에서 가파르게 늘어 직선 연령으로는 부족)
- 같은 사람이 여러 해 반복되므로 통합 모형은 개인 단위 클러스터 표준오차
- 질환은 통제하지 않음 (비만 → 질환 → 의료비의 매개변수)
- 그래프 글자는 코랩에 한글 글꼴이 없어 영어로 표기
'''),
('markdown', SETUP_MD), ('code', SETUP), ('markdown', LOAD_MD), ('code', LOAD),
('markdown', '''
## 1. 6개년 통합 분석 데이터
연도별 정제(src/clean.py) → 위아래로 쌓기 → 건강보험 가입자(의료급여·국가유공자 제외).
모형 변수에 결측이 있는 행은 적합 전에 제거한다(클러스터 묶음과 행을 일치시키기 위해).
'''),
('code', '''
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from src.clean import clean_khp, BMI_LABELS

clean = {y: clean_khp(r, y) for y, r in raw.items()}
pooled = pd.concat(clean.values(), ignore_index=True)
pooled = pooled[pooled['의료급여'] == 0].copy()
pooled['체중군'] = pooled['체중군'].astype(str)
pooled['연령10'] = pd.cut(pooled['AGE'], bins=[18, 29, 39, 49, 59, 69, 79, 120],
                        labels=['19-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80+']).astype(str)
pooled['원표본'] = pooled['I_WGC'].notna().astype(int)

COLS = ['총본인부담금', '총본인부담금_캡', '체중군', '연령10', '연령대', 'SEX', '소득분위', 'YEAR', 'PIDWON']
pooled = pooled.dropna(subset=COLS).copy()
pos = pooled[pooled['총본인부담금'] > 0].copy()

print(f"건강보험 가입자: {len(pooled):,}건 / {pooled['PIDWON'].nunique():,}명")
print(f"0원 비율: {(pooled['총본인부담금'] == 0).mean():.2%}  → Gamma 대상(0원 초과): {len(pos):,}건")
pd.crosstab(pos['YEAR'], pos['체중군']).reindex(columns=BMI_LABELS)
'''),
('markdown', '''
## 2. 본 결과: 6개년 통합 Gamma GLM (log 링크, PIDWON 클러스터 표준오차)
exp(계수) = 같은 연령대·성별·소득분위·연도에서 정상체중 대비 의료비 배수.
'''),
('code', '''
FORMULA = '{y} ~ C(체중군, Treatment("정상")) + C(연령10) + C(SEX) + C(소득분위) + C(YEAR)'
GAMMA = sm.families.Gamma(link=sm.families.links.Log())

def fit(data, y='총본인부담금', formula=FORMULA, family=GAMMA, cluster=True):
    m = smf.glm(formula.format(y=y), data=data, family=family)
    if cluster:
        return m.fit(cov_type='cluster', cov_kwds={'groups': data['PIDWON']})
    return m.fit(cov_type='HC1')

def ratio_table(res):
    coef = res.params.filter(like='체중군')
    ci = res.conf_int().loc[coef.index]
    t = pd.DataFrame({'배수': np.exp(coef), '하한': np.exp(ci[0]), '상한': np.exp(ci[1]),
                      'p값': res.pvalues[coef.index]})
    t.index = [i.split('T.')[-1].rstrip(']') for i in t.index]
    return t.reindex([g for g in BMI_LABELS if g != '정상'])

main = fit(pos)
main_tab = ratio_table(main)
main_tab.round(3)
'''),
('code', '''
# 클러스터 보정 효과: 계수는 같고 표준오차만 커진다 (보수적 판단)
plain = fit(pos, cluster=False)
se = pd.DataFrame({'계수': main.params, '표준오차(일반 HC1)': plain.bse, '표준오차(클러스터)': main.bse})
se.filter(like='체중군', axis=0).round(4)
'''),
('markdown', '''
## 3. 1인당 초과 본인부담금(AME)과 공단부담 역추산
모든 관측을 정상체중으로 놓고 예측한 의료비와 각 체중군으로 놓고 예측한 의료비의 평균 차이(의료 이용자 기준).
공단부담 = 본인부담 × r / (1 − r), r = 건강보험 보장률(기본 64.9%, 민감도 60·70%).
**배수가 유의하지 않은 체중군의 금액은 점추정치로만 해석한다.**
'''),
('code', '''
def ame(res, data):
    base = res.predict(data.assign(체중군='정상')).mean()
    return pd.Series({g: res.predict(data.assign(체중군=g)).mean() - base
                      for g in BMI_LABELS if g != '정상'})

excess = ame(main, pos)
rates = {'보수(60%)': 0.60, '기본(64.9%)': 0.649, '낙관(70%)': 0.70}
money = pd.DataFrame({'초과본인부담(원)': excess,
                      **{f'공단부담 {k}': excess * r / (1 - r) for k, r in rates.items()}})
money['배수 p값'] = main_tab['p값']
money['유의(p<0.05)'] = money['배수 p값'] < 0.05
os.makedirs('results', exist_ok=True)
money.round(0).to_csv('results/table_excess_pooled.csv', encoding='utf-8-sig')
money.round({'배수 p값': 4}).round(0)
'''),
('markdown', '''
## 4. 비교 · 민감도: 결론이 모형 선택에 흔들리는가
| 모형 | 바꾼 것 | 확인하려는 것 |
| --- | --- | --- |
| 2024 단년 | 2024년만, HC1 | 기존(PPT) 결과와 비교 |
| 99% 캡 | 연도별 상위 1%를 99번째 백분위수로 제한 | 고액 환자 몇 명이 결과를 좌우하는가 |
| 원표본만 | 2024 추가표본 제외 | 추가표본이 결과를 바꾸는가 |
| Tweedie | 0원 포함 | 0원 제외가 결과를 바꾸는가 |
'''),
('code', '''
models = {
    '본 결과 (6개년 Gamma)': main_tab,
    '2024 단년': ratio_table(fit(pos[pos['YEAR'] == 2024], formula=FORMULA.replace(' + C(YEAR)', ''), cluster=False)),
    '99% 캡': ratio_table(fit(pooled[pooled['총본인부담금_캡'] > 0], y='총본인부담금_캡')),
    '원표본만': ratio_table(fit(pos[pos['원표본'] == 1])),
    'Tweedie (0원 포함)': ratio_table(fit(pooled, family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log()))),
}
sens = pd.concat({k: v[['배수', 'p값']] for k, v in models.items()}, axis=1)
sens.to_csv('results/table_sensitivity.csv', encoding='utf-8-sig')
sens.round(3)
'''),
('code', '''
# 발표용 그림: 모형별 배수와 95% 신뢰구간 (forest plot)
eng = {'저체중': 'Under', '비만전단계': 'Pre-obese', '1단계비만': 'Obese I', '고도비만(30+)': 'Obese II+'}
mod_eng = dict(zip(models, ['Main (2019-24 pooled)', '2024 only', '99% cap', 'Original sample', 'Tweedie (incl. 0)']))
fig, ax = plt.subplots(figsize=(8, 5))
groups = [g for g in BMI_LABELS if g != '정상']
for j, (name, tab) in enumerate(models.items()):
    y = np.arange(len(groups)) * (len(models) + 1) + j
    ax.errorbar(tab['배수'], y, xerr=[tab['배수'] - tab['하한'], tab['상한'] - tab['배수']],
                fmt='o', capsize=3, label=mod_eng[name])
ax.axvline(1, color='grey', lw=0.8)
ax.set_yticks(np.arange(len(groups)) * (len(models) + 1) + (len(models) - 1) / 2)
ax.set_yticklabels([eng[g] for g in groups])
ax.invert_yaxis()
ax.set_xlabel('Medical cost ratio vs normal weight (95% CI)')
ax.legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig('results/fig6_cost_ratio_models.png', dpi=300); plt.show()
'''),
('markdown', '''
## 5. 연령대별 모형: 어느 연령대에서 비만의 의료비 차이가 나타나는가
6개년 통합 데이터를 청년(19~39) · 중장년(40~64) · 노년(65+)으로 나눠 같은 모형을 돌린다.
연령대 안에서는 10세 단위 연령으로 다시 통제한다. 결과는 급여 우선 대상(연령) 논의의 근거로 쓴다.
'''),
('code', '''
by_age = {}
for grp, d in pos.groupby('연령대', observed=True):
    by_age[str(grp)] = ratio_table(fit(d))[['배수', '하한', '상한', 'p값']]
age_tab = pd.concat(by_age, axis=1)
age_tab.to_csv('results/table_cost_by_age.csv', encoding='utf-8-sig')
print(pos.groupby(['연령대', '체중군'], observed=True).size().unstack().reindex(columns=BMI_LABELS))
age_tab.round(3)
'''),
('markdown', '''
## 6. 질환 오즈비 (2024년 단년, 신뢰구간 포함)
로지스틱 회귀, 연령대(10세)·성별·소득분위 통제. 결과는 "위험 ○배"가 아니라 **"오즈 ○배"**로 읽는다
(흔한 질환에서는 오즈비가 위험비보다 크게 나온다).
'''),
('code', '''
d24 = clean[2024].copy()
d24 = d24[d24['의료급여'] == 0].copy()
d24['체중군'] = d24['체중군'].astype(str)
d24['연령10'] = pd.cut(d24['AGE'], bins=[18, 29, 39, 49, 59, 69, 79, 120],
                     labels=['19-29', '30-39', '40-49', '50-59', '60-69', '70-79', '80+']).astype(str)
d24['복합질환2+'] = (d24['복합만성질환_10종'] >= 2).astype(float).where(d24['복합만성질환_10종'].notna())

rows = []
for col, name in [('CD1_HTN', '고혈압'), ('CD1_DM', '당뇨병'), ('CD1_DYS', '고지혈증'),
                  ('CD1_OAK', '무릎관절증'), ('복합질환2+', '복합 만성질환 2개 이상')]:
    if col not in d24.columns:
        continue
    sub = d24.dropna(subset=[col, '소득분위'])
    m = smf.logit(f'Q("{col}") ~ C(체중군, Treatment("정상")) + C(연령10) + C(SEX) + C(소득분위)',
                  data=sub).fit(disp=0, cov_type='HC1')
    t = ratio_table(m).rename(columns={'배수': '오즈비'})
    t['유병률(%)'] = sub.groupby('체중군')[col].mean().reindex(t.index) * 100
    t['질환'] = name
    rows.append(t)
odds = pd.concat(rows).reset_index().rename(columns={'index': '체중군'})
odds.to_csv('results/table_odds_ratio_ci_2024.csv', encoding='utf-8-sig', index=False)
odds.round(3)
'''),
('markdown', '''
## 7. 결과 요약 (실행 후 채움)
- 본 결과(6개년 통합): 1단계 비만 ○배 (95% CI ○~○, p=○), 고도비만 ○배 (○~○, p=○)
- 1인당 초과 본인부담 ○원 → 초과 공단부담(64.9%) ○원 (유의한 체중군만 금액으로 해석)
- 민감도: 99% 캡 / 원표본만 / Tweedie에서 방향·유의성이 (유지됨 / 달라짐)
- 연령대별: ○○층에서 비만의 의료비 차이가 (뚜렷함 / 없음)
- 질환 오즈비(2024): 고도비만의 고혈압 오즈 ○배, 당뇨 ○배, 복합 만성질환 2개 이상 오즈 ○배
'''),
]
json.dump(nb(cells), open(sys.argv[1] + '/04_main_model_extended.ipynb', 'w'), ensure_ascii=False, indent=1)
