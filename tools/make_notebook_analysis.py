"""notebooks/02_analysis.ipynb 생성 (발표용 분석: 그래프 + OLS + 공단부담 + 마운자로 시나리오)."""
import json, sys

src = open('tools/make_notebooks_prep.py', encoding='utf-8').read()
g = {}
exec(src.split("check = nb(")[0], g)
nb, SETUP_MD, SETUP, LOAD_MD, LOAD = g['nb'], g['SETUP_MD'], g['SETUP'], g['LOAD_MD'], g['LOAD']

cells = [
('markdown', '''
# 02. 발표용 분석: 체중군별 질환·의료비와 비만 치료제 급여 시나리오

| 단계 | 내용 | 방법 |
| --- | --- | --- |
| 1 | 분석 데이터: 그래프용 2024년 · 회귀용 6개년 통합 | `src/clean.py` (전처리 최종본) |
| 2 | 연령대 × 체중군별 주요 질환 **유병률** (2024) | groupby 평균 → 그룹 막대그래프 |
| 3 | 연령대 × 체중군별 연간 본인부담금 (2024) | groupby 중앙값 → 그룹 막대그래프 |
| 4 | 1인당 초과 본인부담금 (6개년 통합) | OLS 회귀 (연령대·성별·소득분위·연도 통제, 개인 단위 클러스터 표준오차), 계수 = 원 |
| 5 | 초과 공단부담금 | 초과 본인부담 × 0.649 / 0.351 (2024 건강보험 보장률 64.9%) |
| 6 | 마운자로 급여 손익분기 | 감량 효과(임상) × 체중군 간 공단부담 차이 vs 약값 |
| 6-2 | 고위험군 시나리오 | 연령대별·대사질환 유무별 하위집단 OLS → 집단별 손익분기 지원율 |

결정 근거: `docs/decisions.md` (12/08 분석 범위 축소, 12/09 그래프 2024 · 회귀 6개년 통합)
- 그래프는 **최신 실태**를 보여주는 용도라 2024년만 쓴다 (고지혈증 포함, 금액 시점 일치, 1명 = 1번)
- 의료비 회귀는 편차가 커서 **추정 정밀도**를 위해 6개년(2019~2024)을 합친다
'''),
('markdown', SETUP_MD), ('code', SETUP), ('markdown', LOAD_MD), ('code', LOAD),
('markdown', '''
## 0-3. 한글 그래프 설정
코랩에는 한글 글꼴이 없어 나눔고딕을 설치한다. (로컬 Windows는 맑은 고딕 사용)
'''),
('code', '''
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

if IN_COLAB:
    os.system('apt-get -qq install -y fonts-nanum > /dev/null')
    fm.fontManager.addfont('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')
    plt.rcParams['font.family'] = 'NanumGothic'
else:
    plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('results', exist_ok=True)
'''),
('markdown', '''
## 1. 분석 데이터
- 그래프(2·3): 2024년 성인 전체
- 회귀·공단부담·시나리오(4~6): 2019~2024년 6개년 통합, 건강보험 가입자(의료급여·국가유공자 제외).
  같은 사람이 여러 해 들어가므로 건수와 명수가 다르다.
'''),
('code', '''
from src.clean import clean_khp, BMI_LABELS

clean = {y: clean_khp(r, y) for y, r in raw.items()}
AGE_LABELS = ['청년층(19~39세)', '중장년층(40~64세)', '노년층(65세+)']

# 그래프용: 2024년
d = clean[2024]

# 회귀용: 6개년 통합, 건강보험 가입자, 모형 변수 결측 제거(클러스터 묶음과 행 일치)
pooled = pd.concat(clean.values(), ignore_index=True)
pooled = pooled[pooled['의료급여'] == 0].copy()
pooled = pooled.dropna(subset=['총본인부담금', '체중군', '연령대', 'SEX', '소득분위', 'YEAR', 'PIDWON']).copy()

print(f'그래프용 2024 성인: {len(d):,}명')
print(f"회귀용 6개년 통합: {len(pooled):,}건 / {pooled['PIDWON'].nunique():,}명")
pd.crosstab(d['연령대'], d['체중군']).reindex(columns=BMI_LABELS)
'''),
('markdown', '''
## 2. 연령대 × 체중군별 주요 질환 유병률
유병률 = 해당 질환이 있는 사람의 비율(%). 단면 자료라 "발병률"(새로 생긴 비율)이 아니라 "유병률"이다.
같은 연령대 안에서 체중군을 비교하므로, 나이 때문에 생긴 차이가 섞이지 않는다.
'''),
('code', '''
DIS = {'CD1_HTN': '고혈압', 'CD1_DM': '당뇨병', 'CD1_DYS': '고지혈증', 'CD1_OAK': '무릎관절증'}
prev = (d.groupby(['연령대', '체중군'], observed=True)[list(DIS)].mean() * 100).rename(columns=DIS)
prev.round(1)
'''),
('code', '''
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
plot_df = prev.reset_index()
for ax, name in zip(axes.flat, DIS.values()):
    sns.barplot(data=plot_df, x='연령대', y=name, hue='체중군', hue_order=BMI_LABELS,
                order=AGE_LABELS, palette='YlOrRd', ax=ax)
    ax.set_title(f'{name} 유병률 (%)', fontweight='bold')
    ax.set_xlabel(''); ax.set_ylabel('유병률 (%)')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend_.remove()
handles, labels = axes.flat[0].get_legend_handles_labels()
plt.tight_layout(rect=(0, 0, 1, 0.91))   # 위쪽 9%를 제목·범례 자리로 비워 둠
fig.suptitle('연령대·체중군별 주요 만성질환 유병률 (2024년 성인)', y=0.995, fontsize=14, fontweight='bold')
fig.legend(handles, labels, title='체중군', loc='upper center', bbox_to_anchor=(0.5, 0.97), ncol=5, frameon=False)
plt.savefig('results/fig1_prevalence_by_age_weight.png', dpi=300, bbox_inches='tight'); plt.show()
'''),
('markdown', '''
## 3. 연령대 × 체중군별 연간 본인부담금
의료비는 소수 고액 환자가 평균을 크게 끌어올리므로 중앙값으로 비교한다.
'''),
('code', '''
cost = d.groupby(['연령대', '체중군'], observed=True).agg(
    인원=('PIDWON', 'count'),
    중앙값_만원=('총본인부담금', lambda x: x.median() / 10000),
    평균_만원=('총본인부담금', lambda x: x.mean() / 10000)).round(1)
cost
'''),
('code', '''
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=cost.reset_index(), x='연령대', y='중앙값_만원', hue='체중군',
            order=AGE_LABELS, hue_order=BMI_LABELS, palette='Blues', ax=ax)
ax.set_title('연령대·체중군별 연간 본인부담금 중앙값 (2024년 성인)', fontweight='bold')
ax.set_xlabel(''); ax.set_ylabel('연간 본인부담금 중앙값 (만 원)')
ax.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout(); plt.savefig('results/fig2_cost_by_age_weight.png', dpi=300); plt.show()
'''),
('markdown', '''
## 4. 1인당 초과 본인부담금 (OLS 회귀, 6개년 통합)
본인부담금 ~ 체중군(기준: 정상) + 연령대 + 성별 + 소득분위 + 연도.
계수 = "같은 연령대·성별·소득·연도이면 정상체중보다 연간 몇 원 더 쓰는가".
- 연도 더미(C(YEAR)): 해마다 다른 의료비 수준(물가·수가 변화)을 걸러낸다
- 개인 단위 클러스터 표준오차: 같은 사람이 여러 해 반복되므로, 반복 응답을 독립된 사람으로 세지 않도록 보정한다
- **p ≥ 0.05인 체중군은 통계적으로 확인되지 않은 차이로 해석한다.**
'''),
('code', '''
import statsmodels.formula.api as smf

ols = smf.ols('총본인부담금 ~ C(체중군, Treatment("정상")) + C(연령대) + C(SEX) + C(소득분위) + C(YEAR)',
              data=pooled).fit(cov_type='cluster', cov_kwds={'groups': pooled['PIDWON']})
coef = ols.params.filter(like='체중군')
ci = ols.conf_int().loc[coef.index]
excess = pd.DataFrame({'초과 본인부담(원)': coef, '95% 하한': ci[0], '95% 상한': ci[1],
                       'p값': ols.pvalues[coef.index]})
excess.index = [i.split('T.')[-1].rstrip(']') for i in excess.index]
excess = excess.reindex([g for g in BMI_LABELS if g != '정상'])
excess['유의(p<0.05)'] = excess['p값'] < 0.05
excess.round({'초과 본인부담(원)': 0, '95% 하한': 0, '95% 상한': 0, 'p값': 4})
'''),
('markdown', '''
## 5. 초과 공단부담금 역추산
의료패널에는 환자가 낸 돈(본인부담)만 있다. 건강보험 보장률 r = 64.9%(2024, 국민건강보험공단 진료비 실태조사)를 적용해
공단부담 = 본인부담 × r / (1 − r) 로 추정한다. 전체 평균 보장률을 일괄 적용한 추정치다.
'''),
('code', '''
R = 0.649
excess['초과 공단부담(원)'] = excess['초과 본인부담(원)'] * R / (1 - R)
excess['초과 총진료비(원)'] = excess['초과 본인부담(원)'] / (1 - R)
excess.round(0).to_csv('results/table_excess_cost_pooled.csv', encoding='utf-8-sig')
excess[['초과 본인부담(원)', '초과 공단부담(원)', '초과 총진료비(원)', 'p값', '유의(p<0.05)']] \\
    .round({'초과 본인부담(원)': 0, '초과 공단부담(원)': 0, '초과 총진료비(원)': 0, 'p값': 4})
'''),
('markdown', '''
## 6. 마운자로 급여 손익분기 시나리오
**질문:** 고도비만 환자가 치료제로 체중군이 한 단계 내려가면, 공단은 1인당 연간 얼마를 아끼는가? 그 금액이 약값의 몇 %인가?

가정 (외부 자료, 발표 시 출처 표시)
- 약값: 마운자로 4펜(4주) 전국 약국 평균 2.5mg 296,911원 / 5mg 391,112원 / 7.5mg 547,716원 (닥터나우, 2026-11-12)
- 감량 효과: 임상시험 72주 투여 최대 22.5% 체중 감소 → 약 20% 감량 시 BMI 32 → 약 25.6 (고도비만 → 1단계)
- 연간 투약 = 4주분 × 13회

절감액(우리 데이터) = 고도비만과 1단계비만의 초과 공단부담 차이. 점추정치이며, 위 OLS에서 유의하지 않으면 그 점을 함께 밝힌다.
'''),
('code', '''
PRICE_4W = {'2.5mg (시작)': 296_911, '5mg': 391_112, '7.5mg': 547_716}
LOSS = 0.20
bmi0 = 32.0
print(f'BMI {bmi0} → {bmi0 * (1 - LOSS):.1f} (20% 감량 가정)')

saving = excess.loc['고도비만(30+)', '초과 공단부담(원)'] - excess.loc['1단계비만', '초과 공단부담(원)']
saving_to_normal = excess.loc['고도비만(30+)', '초과 공단부담(원)']

scen = pd.DataFrame({
    '연간 약값(원)': {k: v * 13 for k, v in PRICE_4W.items()},
})
scen['고도→1단계 연 절감 공단부담(원)'] = saving
scen['손익분기 공단 지원율(%)'] = scen['고도→1단계 연 절감 공단부담(원)'] / scen['연간 약값(원)'] * 100
scen['(참고) 고도→정상 절감 시 지원율(%)'] = saving_to_normal / scen['연간 약값(원)'] * 100
scen.to_csv('results/table_mounjaro_breakeven.csv', encoding='utf-8-sig')
scen.round(1)
'''),
('markdown', '''
### 해석 가이드
- **손익분기 공단 지원율:** 공단이 약값의 이 비율까지만 지원하면, 감량으로 줄어드는 의료비와 지원액이 같아진다(재정 중립).
- 이 비율이 낮으면 "전액 급여 → 재정 절감"은 이 데이터로 뒷받침되지 않는다. 결론은 **재정 중립 범위의 부분 급여(높은 본인부담률) + 동반 질환이 있는 고위험군 우선**으로 정리한다.
  (참고: 비만대사수술도 BMI 27.5 이상 제2형 당뇨 환자에게 본인부담률 80%를 적용)
- 이 계산은 1년 단위 직접 의료비만 본 것이다. 장기 합병증(심뇌혈관, 인공관절) 예방 효과는 포함하지 않아 절감액이 **보수적으로(작게)** 잡힌다 → 한계로 명시.
'''),
('markdown', '''
## 6-2. 고위험군 시나리오 (탐색적 하위집단 분석)
**질문:** 비만의 초과 의료비, 그리고 감량으로 아낄 수 있는 공단부담이 **어떤 집단에서 더 큰가?** → 급여 우선 대상 근거

같은 OLS(6개년 통합, 클러스터 표준오차)를 하위집단별로 따로 돌려 비교한다.
- **연령대별:** 청년 / 중장년 / 노년 (그래프에서 연령대별 차이가 컸음)
- **대사질환 유무별:** 고혈압 또는 당뇨가 있는 사람 / 둘 다 없는 사람 (6개년 공통 조사 질환. 고지혈증은 2024년만 있어 제외)

주의
- 결과를 보고 고른 비교가 아니라 사전에 정한 두 기준(연령대, 대사질환)만 본다. 그래도 여러 집단을 비교하므로 **탐색적 결과**로 해석한다
- 하위집단은 인원이 적어 신뢰구간이 넓어진다. 고도비만 인원이 적은 집단(예: 노년층)은 특히 불확실하다
- 대사질환 유무로 나눈 비교는 "질환이 있는 비만자에게 지원하면 얼마를 아끼는가"를 보기 위한 **대상 선정용 기술 비교**다 (질환을 통제한 인과 추정이 아님)
'''),
('code', '''
pooled['대사질환'] = np.where(pooled[['CD1_HTN', 'CD1_DM']].isna().all(axis=1), np.nan,
                         ((pooled['CD1_HTN'] == 1) | (pooled['CD1_DM'] == 1)).astype(float))

def subgroup(data, formula):
    m = smf.ols(formula, data=data).fit(cov_type='cluster', cov_kwds={'groups': data['PIDWON']})
    get = lambda g: m.params.get(f'C(체중군, Treatment("정상"))[T.{g}]', np.nan)
    pv = lambda g: m.pvalues.get(f'C(체중군, Treatment("정상"))[T.{g}]', np.nan)
    n_obese = (data['체중군'] == '고도비만(30+)').sum()
    saving = (get('고도비만(30+)') - get('1단계비만')) * R / (1 - R)
    return {'건수': len(data), '고도비만 건수': n_obese,
            '1단계 초과본인부담(원)': get('1단계비만'), '1단계 p': pv('1단계비만'),
            '고도 초과본인부담(원)': get('고도비만(30+)'), '고도 p': pv('고도비만(30+)'),
            '고도→1단계 연 절감 공단부담(원)': saving,
            '손익분기 지원율 2.5mg(%)': saving / (PRICE_4W['2.5mg (시작)'] * 13) * 100,
            '손익분기 지원율 7.5mg(%)': saving / (PRICE_4W['7.5mg'] * 13) * 100}

F_ALL = '총본인부담금 ~ C(체중군, Treatment("정상")) + C(연령대) + C(SEX) + C(소득분위) + C(YEAR)'
F_IN_AGE = '총본인부담금 ~ C(체중군, Treatment("정상")) + AGE + C(SEX) + C(소득분위) + C(YEAR)'   # 연령대 안에서는 나이로 통제

rows = {'전체': subgroup(pooled, F_ALL)}
for grp in AGE_LABELS:
    rows[grp] = subgroup(pooled[pooled['연령대'] == grp], F_IN_AGE)
dm = pooled.dropna(subset=['대사질환'])
rows['대사질환 있음 (고혈압·당뇨)'] = subgroup(dm[dm['대사질환'] == 1], F_ALL)
rows['대사질환 없음'] = subgroup(dm[dm['대사질환'] == 0], F_ALL)

risk = pd.DataFrame(rows).T
risk.to_csv('results/table_highrisk_scenario.csv', encoding='utf-8-sig')
risk.round({'1단계 p': 4, '고도 p': 4, '손익분기 지원율 2.5mg(%)': 1, '손익분기 지원율 7.5mg(%)': 1}) \\
    .round({c: 0 for c in ['1단계 초과본인부담(원)', '고도 초과본인부담(원)', '고도→1단계 연 절감 공단부담(원)']})
'''),
('code', '''
# 발표용 그림: 집단별 고도비만의 1인당 연간 초과 공단부담 (정상체중 대비)
plot = risk['고도 초과본인부담(원)'] * R / (1 - R) / 10000
colors = ['#9ca3af'] + ['#60a5fa'] * 3 + ['#ef4444', '#fca5a5']
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.barh(plot.index[::-1], plot.values[::-1], color=colors[::-1])
ax.axvline(0, color='grey', lw=0.8)
for i, (v, pval) in enumerate(zip(plot.values[::-1], risk['고도 p'].values[::-1])):
    label = f'{v:,.1f}만 원' + ('' if pval < 0.05 else ' (유의X)')
    ax.text(v + (0.8 if v >= 0 else -0.8), i, label, va='center', fontsize=9,
            ha='left' if v >= 0 else 'right')   # 음수 막대는 왼쪽에 글자
ax.set_xlim(min(plot.min(), 0) - 15, plot.max() * 1.25)   # 글자가 틀 밖으로 나가지 않게 여백
ax.set_xlabel('고도비만의 1인당 연간 초과 공단부담 (만 원, 정상체중 대비)')
ax.set_title('어떤 집단에서 비만의 공단부담이 큰가 (6개년 OLS, 보장률 64.9%)', fontweight='bold')
plt.tight_layout(); plt.savefig('results/fig3_highrisk_gongdan.png', dpi=300); plt.show()
'''),
('markdown', '''
## 7. 결과 요약 (2026-12-09 실행 결과)

**분석 대상:** 그래프 2024년 성인 12,346명 / 회귀 6개년 통합 건강보험 가입자 60,016건(15,814명)

**① 질환 유병률 (2024, 같은 연령대 안에서 비교)**
- 중장년·노년층에서 체중군이 높을수록 고혈압·당뇨·고지혈증 유병률이 계단식으로 증가
  - 고혈압: 중장년 정상 14.7% → 고도비만 40.8%, 노년 정상 51.2% → 고도비만 82.6%
  - 당뇨: 중장년 7.8% → 20.0%, 노년 24.1% → 34.8%
  - 고지혈증: 중장년 16.2% → 29.6%, 노년 42.4% → 63.6%
- 무릎관절증은 노년층에서 두드러짐: 정상 31.8% → 1단계 41.6% → 고도비만 59.8%
- 청년층은 유병률 자체가 낮지만 고도비만에서 고혈압 11.4%, 당뇨 7.4%로 정상(0.3%, 0.6%)과 차이가 큼

**② 연간 본인부담금 중앙값 (2024)**
- 중장년: 정상 51.7만 원 → 고도비만 62.2만 원 / 노년: 정상 82.8만 원 → 고도비만 112.3만 원
- 청년층은 체중군별 차이가 뚜렷하지 않음 (24.0~29.2만 원)

**③ 1인당 연간 초과 본인부담금 (OLS, 6개년 통합, 연령대·성별·소득분위·연도 통제, 정상체중 대비)**
| 체중군 | 초과 본인부담 | 95% 신뢰구간 | p값 | 유의 |
| --- | --- | --- | --- | --- |
| 저체중 | −37,348원 | −136,658 ~ 61,962 | ≈0.46 | 아니오 |
| 비만전단계 | +30,492원 | −19,342 ~ 80,326 | ≈0.23 | 아니오 |
| 1단계 비만 | **+102,792원** | 49,377 ~ 156,206 | < 0.001 | **예** |
| 고도비만(30+) | **+170,597원** | 63,828 ~ 277,366 | ≈0.002 | **예** |

(p값은 첫 실행 시 표시 반올림 오류로 0.0으로 보여, 신뢰구간에서 역산한 근사값. 다음 실행부터 정확한 값이 표시됨)

**④ 초과 공단부담금 (보장률 64.9%)**
- 1단계 비만: 1인당 연 **190,062원** (초과 총진료비 292,854원)
- 고도비만: 1인당 연 **315,435원** (초과 총진료비 486,032원)

**⑤ 마운자로 손익분기 (BMI 32 → 25.6, 20% 감량 가정)**
- 고도비만 → 1단계 감량 시 1인당 연 공단부담 절감: **125,372원**
- 연간 약값(4주분 × 13회): 2.5mg 3,859,843원 / 5mg 5,084,456원 / 7.5mg 7,120,308원
- 손익분기 공단 지원율: **1.8~3.2%** (참고: 정상체중까지 내려가는 경우 4.4~8.2%)

**⑥ 고위험군 시나리오 (6-2, 탐색적 하위집단 분석, 6개년 OLS)**
| 집단 | 건수 (고도비만) | 1단계 초과본인부담 | 고도비만 초과본인부담 | 고도→1단계 연 절감 공단부담 | 손익분기 지원율 |
| --- | --- | --- | --- | --- | --- |
| 전체 | 60,016 (2,241) | +102,792원 (p=0.0002) | +170,597원 (p=0.0017) | 125,372원 | 1.8~3.2% |
| 청년층 (19~39) | 9,491 (681) | +41,578원 (p=0.24) | +51,202원 (p=0.29) | 17,795원 | 0.2~0.5% |
| **중장년층 (40~64)** | 25,135 (982) | +93,160원 (p=0.039) | **+276,041원 (p=0.006)** | **338,149원** | **4.7~8.8%** |
| 노년층 (65+) | 25,390 (578) | +141,576원 (p=0.001) | +257,764원 (p=0.012) | 214,832원 | 3.0~5.6% |
| 대사질환 있음 (고혈압·당뇨) | 23,662 (1,067) | +16,586원 (p=0.74) | +142,847원 (p=0.15) | 233,456원 | 3.3~6.0% |
| 대사질환 없음 | 36,354 (1,174) | +46,069원 (p=0.13) | −13,745원 (p=0.77) | −110,595원 | (절감 없음) |

(손익분기 지원율 범위: 7.5mg ~ 2.5mg 연간 약값 기준)

**⑥ 해석**
- **연령대:** 비만의 초과 의료비는 **중장년·노년층에서만 유의**하고 청년층에서는 확인되지 않는다.
  특히 중장년 고도비만은 정상 대비 연 +276,041원으로 가장 크고, 1단계로 내려가면 공단부담이 연 33.8만 원 줄어 손익분기 지원율이 전체(1.8~3.2%)의 약 2.7배(4.7~8.8%)다.
  → 급여 우선 대상은 **중장년(40~64세) 고도비만**이 가장 효율적이다.
- **대사질환:** 질환 유무로 나누면 두 집단 모두 비만의 초과 의료비가 유의하지 않다. 특히 대사질환이 없는 비만자는 정상체중과 의료비 차이가 없다(−13,745원, p=0.77).
  → 비만의 의료비는 **고혈압·당뇨 같은 질환을 거쳐서 발생**한다는 뜻으로 읽을 수 있다(질환이 비만→의료비의 중간 경로).
  질환이 없는 비만자에게 지원하면 단기 재정 절감은 기대하기 어렵고, 효과는 장기적인 질환 예방에서 나온다.
- 하위집단 비교는 인원이 줄어 신뢰구간이 넓고 여러 집단을 비교한 탐색적 결과이므로, "경향"으로 제시한다.
'''),
]
json.dump(nb(cells), open(sys.argv[1] + '/02_analysis.ipynb', 'w'), ensure_ascii=False, indent=1)
