# 데이터 분석 · 머신러닝 학습 노트 (`data-analysis-study-note`)

> **버전:** `v0.2` · **구성:** `Track 1 ~ Track 12` (42편) + Python 미니 실습 6종 · **공개 범위:** 공개 (`Public`) · **자매 노트:** [w3c-ontology-study-notes](https://github.com/WMJOON/w3c-ontology-study-notes)

**“온톨로지(명시적 도메인 구조·공리·검증) 위에 데이터 분석·통계·머신러닝(확률·패턴·예측)을 더해 보자”**는 취지로 정리하는 학습 필기노트입니다.

**지표 읽기 → 지표 설계 → 빈도주의 기초통계 → 베이즈 통계 → 실험·인과(DAG × 온톨로지) → 다변량·PCA·임베딩(UMAP) → 머신러닝 핵심(트리 × 온톨로지) → 그래프 분석 → 분석 결과 리뷰 → 실전 심화(랭킹·시계열·밴딧·생존분석)** 순으로 원리·수식·직관을 차근차근 연결합니다.

---

## 전체 목차 ([상세 로드맵](docs/01-학습-로드맵.md) · [분석기법 용어 사전](docs/02-분석기법-용어사전.md) · [알고리즘 특성별 비교표](docs/03-알고리즘-특성별-비교표.md) · [파라미터 가이드](docs/04-알고리즘-파라미터-가이드.md))

- **Track 1. 지표를 보는 법 (`notes/01-concepts/01-metrics/`)** *(5편)*
  1. [01-지표란 무엇인가](notes/01-concepts/01-metrics/01-지표란_무엇인가.md)
  2. [02-비율과 변화율의 함정](notes/01-concepts/01-metrics/02-비율과_변화율의_함정.md)
  3. [03-평균의 함정과 분포 읽기](notes/01-concepts/01-metrics/03-평균의_함정과_분포_읽기.md)
  4. [04-시계열과 추세 읽기](notes/01-concepts/01-metrics/04-시계열과_추세_읽기.md)
  5. [05-지표 분해와 코호트](notes/01-concepts/01-metrics/05-지표_분해와_코호트.md)
- **Track 2. 지표 체계 설계 (`notes/01-concepts/02-metric-design/`)** *(3편)*
  1. [01-북극성 지표와 지표 계층](notes/01-concepts/02-metric-design/01-북극성_지표와_지표_계층.md)
  2. [02-퍼널과 리텐션 구조](notes/01-concepts/02-metric-design/02-퍼널과_리텐션_구조.md)
  3. [03-수익화 지표: ARPU·LTV·CAC](notes/01-concepts/02-metric-design/03-수익화_지표_ARPU_LTV_CAC.md)
- **Track 3. 빈도주의 기초통계 검정 (`notes/01-concepts/03-statistics/`)** *(5편)*
  1. [01-표본과 신뢰구간](notes/01-concepts/03-statistics/01-표본과_신뢰구간.md)
  2. [02-가설검정과 p-value](notes/01-concepts/03-statistics/02-가설검정과_p-value.md)
  3. [03-평균 비교: t-검정과 ANOVA](notes/01-concepts/03-statistics/03-평균_비교_t검정과_ANOVA.md)
  4. [04-범주와 비율 비교: 카이제곱 검정](notes/01-concepts/03-statistics/04-범주와_비율_비교_카이제곱_검정.md)
  5. [05-상관·회귀 기초와 다중 비교 함정](notes/01-concepts/03-statistics/05-상관_회귀_기초와_다중비교.md)
- **Track 4. 베이즈 통계 (`notes/01-concepts/04-bayesian/`)** *(4편)*
  1. [01-빈도주의 vs 베이즈, 그리고 베이즈 정리](notes/01-concepts/04-bayesian/01-빈도주의_vs_베이즈와_베이즈_정리.md)
  2. [02-켤레 사전분포와 Beta-Binomial 업데이트](notes/01-concepts/04-bayesian/02-켤레_사전분포와_Beta-Binomial_업데이트.md)
  3. [03-신용구간과 베이즈 A/B 테스트](notes/01-concepts/04-bayesian/03-신용구간과_베이즈_AB테스트.md)
  4. [04-MCMC와 베이즈 모델링 직관](notes/01-concepts/04-bayesian/04-MCMC와_베이즈_모델링_직관.md)
- **Track 5. 실험(A/B 테스트)과 인과 추론 (`notes/01-concepts/05-causality/`)** *(3편)*
  1. [01-상관과 인과 — 교란변수와 DAG](notes/01-concepts/05-causality/01-상관과_인과_교란변수와_DAG.md)
  2. [02-A/B 테스트 설계와 실패 패턴](notes/01-concepts/05-causality/02-AB테스트_설계와_실패_패턴.md)
  3. [03-준실험 직관: DID와 매칭](notes/01-concepts/05-causality/03-준실험_직관_DID와_매칭.md)
- **Track 6. 다변량 분석과 차원 축소 (`notes/01-concepts/06-multivariate/`)** *(4편)*
  1. [01-공분산·상관행렬과 표준화](notes/01-concepts/06-multivariate/01-공분산_상관행렬과_표준화.md)
  2. [02-주성분 분석 (PCA)](notes/01-concepts/06-multivariate/02-주성분_분석_PCA.md)
  3. [03-다중회귀와 다중공선성·정규화](notes/01-concepts/06-multivariate/03-다중회귀와_다중공선성_정규화.md)
  4. [04-군집화와 비선형 시각화: t-SNE·UMAP](notes/01-concepts/06-multivariate/04-군집화와_비선형_시각화_tSNE_UMAP.md)
- **Track 7. 머신러닝 핵심 (`notes/01-concepts/07-machine-learning/`)** *(6편)*
  1. [01-지도학습 뼈대: 손실함수·경사하강법](notes/01-concepts/07-machine-learning/01-지도학습_뼈대와_손실함수_경사하강법.md)
  2. [02-로지스틱 회귀와 분류 평가지표](notes/01-concepts/07-machine-learning/02-로지스틱_회귀와_분류_평가지표.md)
  3. [03-트리 모델과 앙상블: 랜덤포레스트·부스팅](notes/01-concepts/07-machine-learning/03-트리_모델과_앙상블_랜덤포레스트_부스팅.md)
  4. [04-교차검증 · 하이퍼파라미터 · 데이터 누수](notes/01-concepts/07-machine-learning/04-교차검증_하이퍼파라미터_데이터누수.md)
  5. [05-피처 엔지니어링과 전처리](notes/01-concepts/07-machine-learning/05-피처_엔지니어링과_전처리.md)
  6. [06-모델 해석(SHAP)과 실전 ML 워크플로우](notes/01-concepts/07-machine-learning/06-모델_해석_SHAP과_실전_ML_워크플로우.md)
- **Track 8. 그래프(네트워크) 분석 (`notes/01-concepts/08-graph-analysis/`)** *(2편)*
  1. [01-그래프 기초와 중심성 지표](notes/01-concepts/08-graph-analysis/01-그래프_기초와_중심성_지표.md)
  2. [02-커뮤니티 탐지와 경로 분석](notes/01-concepts/08-graph-analysis/02-커뮤니티_탐지와_경로_분석.md)
- **Track 9. 분석 결과·쿼리 리뷰 (`notes/01-concepts/09-review/`)** *(1편)*
  1. [01-SQL·파이썬 분석 결과 리뷰 체크리스트](notes/01-concepts/09-review/01-SQL_파이썬_분석결과_리뷰_체크리스트.md)
- **Track 10. 실전 심화 주제 (`notes/01-concepts/10-advanced/`)** *(4편)*
  1. [01-검색 · 추천 · RAG 랭킹 평가지표](notes/01-concepts/10-advanced/01-검색_추천_랭킹_평가지표.md)
  2. [02-시계열 예측과 이상 탐지](notes/01-concepts/10-advanced/02-시계열_예측과_이상_탐지.md)
  3. [03-확률 보정 · 업리프트 모델링 · 밴딧](notes/01-concepts/10-advanced/03-확률보정_업리프트_밴딧.md)
  4. [04-생존 분석: 카플란-마이어와 콕스 회귀](notes/01-concepts/10-advanced/04-생존_분석_카플란마이어_콕스회귀.md)
- **Track 11. 지식그래프 ML (`notes/01-concepts/11-kg-ml/`)** *(3편)*
  1. [01-지식그래프 임베딩 (KGE): TransE · RotatE](notes/01-concepts/11-kg-ml/01-지식그래프_임베딩_TransE_RotatE.md)
  2. [02-그래프 신경망(GNN) 직관: GCN · GraphSAGE · GAT](notes/01-concepts/11-kg-ml/02-그래프_신경망_GNN_직관.md)
  3. [03-온톨로지 × ML 하이브리드 엔드투엔드 파이프라인](notes/01-concepts/11-kg-ml/03-온톨로지_ML_하이브리드_파이프라인.md)
- **Track 12. LLM · 에이전트 평가(Evals)의 통계학 (`notes/01-concepts/12-eval-statistics/`)** *(2편)*
  1. [01-모델 비교와 맥니마 검정 · 부트스트랩](notes/01-concepts/12-eval-statistics/01-모델_비교와_맥니마_검정_부트스트랩.md)
  2. [02-LLM 심판과 평가자 일치도: Cohen's Kappa · Krippendorff's Alpha](notes/01-concepts/12-eval-statistics/02-LLM_심판과_평가자_일치도_카파.md)
- **Python 미니 실습 모음 (`notes/02-examples/`)** *(6종)*
  - [실습 안내 및 실행법 (README)](notes/02-examples/README.md)
- **실무 통합 사례집 (`notes/03-cases/`)** *(글 · 원문 링크 · 실행 스크립트 묶음 4종)*
  - [사례 목차 (README)](notes/03-cases/README.md)
  1. [사례 01. 전환율 착시와 A/B 의사결정](notes/03-cases/01-ab-decision/README.md) (`run_case.py` 동봉)
  2. [사례 02. 온톨로지 기반 기업 리스크 ML](notes/03-cases/02-ontology-risk-ml/README.md) (`run_case.py` 동봉)
  3. [사례 03. RAG · 에이전트 Eval 검증 사례](notes/03-cases/03-rag-eval/README.md) (`run_case.py` 동봉)
  4. [사례 04. KGE · GNN 실제 성능과 실무 선택](notes/03-cases/04-kg-ml-benchmark/README.md) (`run_case.py` 동봉)

---

## 폴더 구조

```text
data-analysis-study-note/
├── docs/
│   ├── 01-학습-로드맵.md
│   ├── 02-분석기법-용어사전.md
│   ├── 03-알고리즘-특성별-비교표.md
│   ├── 04-알고리즘-파라미터-가이드.md
│   └── dds/                  # DDS Turtle ABox (53편) + SHACL 검증 결과 (53/53 PASS)
└── notes/
    ├── 01-concepts/          # 개념 노트 (Track 1 ~ Track 12 · 42편)
    ├── 02-examples/          # Python 미니 실습 스크립트 (6종)
    └── 03-cases/             # 실무 통합 사례집 (4종)
```

> **릴리스 이력:**
> - `v0.2` (2026-12-11) — Track 11(지식그래프 ML: KGE·GNN·TTL→ML), Track 12(LLM·에이전트 평가 통계: McNemar·Bootstrap·Kappa) 5편 및 Python 실습 2종(`05`, `06`) 추가.
> - `v0.1` (2026-12-11) — Track 1~10 전 트랙(37편), 수식(`$$...$$`) 73개, Mermaid 차트 45개, 분석기법 용어 사전, Python 미니 실습 4종 초판 공개.
