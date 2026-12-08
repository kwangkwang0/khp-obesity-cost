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
fig.legend(handles, labels, title='체중군', loc='upper center', ncol=5)
fig.suptitle('연령대·체중군별 주요 만성질환 유병률 (2024년 성인)', y=1.02, fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig('results/fig1_prevalence_by_age_weight.png', dpi=300, bbox_inches='tight'); plt.show()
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
excess.round({'p값': 4}).round(0)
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
excess[['초과 본인부담(원)', '초과 공단부담(원)', '초과 총진료비(원)', 'p값', '유의(p<0.05)']].round({'p값': 4}).round(0)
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
## 7. 결과 요약 (실행 후 채움)
- 질환 유병률: 같은 연령대 안에서 체중군이 높을수록 고혈압·당뇨·고지혈증·무릎관절증 유병률이 (증가 / 일정하지 않음)
- 초과 본인부담(OLS, 6개년 통합 ○건/○명): 1단계 비만 ○원 (p=○), 고도비만 ○원 (p=○)
- 초과 공단부담(64.9%): 1단계 ○원, 고도비만 ○원
- 마운자로 손익분기: 고도→1단계 감량 시 연 ○원 절감 → 약값 대비 손익분기 지원율 ○~○%
'''),
]
json.dump(nb(cells), open(sys.argv[1] + '/02_analysis.ipynb', 'w'), ensure_ascii=False, indent=1)
