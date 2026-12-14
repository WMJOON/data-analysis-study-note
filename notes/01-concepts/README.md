# 개념 노트 전체 목차 (`notes/01-concepts/`)

> **상위 목차:** [README.md](../../README.md) · [학습 로드맵](../../docs/01-학습_로드맵.md) · [분석기법 용어 사전](../../docs/02-분석기법_용어사전.md) · [알고리즘 특성별 비교표](../../docs/03-알고리즘_특성별_비교표.md) · [파라미터 가이드](../../docs/04-알고리즘_파라미터_가이드.md)
>
> **구성:** `Track 1 ~ Track 12` 총 **43편** — 지표 읽기부터 통계·베이즈·인과추론·다변량·머신러닝·그래프·지식그래프 ML·LLM 평가 통계까지 순서대로 정리했습니다.

---

## Track 1. 지표를 보는 법 (`01-metrics/`, 5편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-지표란 무엇인가](01-metrics/01-지표란_무엇인가.md) | 허영 지표 vs 실행 가능 지표, 분자·분모 정의, 집계 단위(유저·세션·이벤트) |
| 2 | [02-비율과 변화율의 함정](01-metrics/02-비율과_변화율의_함정.md) | `%` vs `%p`, 기저효과, 심슨의 역설(Simpson's Paradox), 가중평균 vs 단순평균 |
| 3 | [03-평균의 함정과 분포 읽기](01-metrics/03-평균의_함정과_분포_읽기.md) | 평균·중앙값·백분위수(P50/P90/P99), 왜도·이상치·롱테일 분포 |
| 4 | [04-시계열과 추세 읽기](01-metrics/04-시계열과_추세_읽기.md) | 추세·계절성·노이즈 분해, 이동평균, YoY/MoM/WoW/**QoQ/TTM/YTD** 비교 |
| 5 | [05-지표 분해와 코호트](01-metrics/05-지표_분해와_코호트.md) | KPI 트리(곱셈·덧셈 분해), 세그먼트 드릴다운, 코호트(Cohort) 분석 |

## Track 2. 지표 체계 설계 (`02-metric_design/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-북극성 지표와 지표 계층](02-metric_design/01-북극성_지표와_지표_계층.md) | NSM, 입력/출력 지표, 가드레일 지표, 굿하트의 법칙(Goodhart's Law) |
| 2 | [02-퍼널과 리텐션 구조](02-metric_design/02-퍼널과_리텐션_구조.md) | AARRR 퍼널 전환율, Classic/Rolling/Unbounded 리텐션, Stickiness(DAU/MAU) |
| 3 | [03-수익화 지표: ARPU·LTV·CAC](02-metric_design/03-수익화_지표_ARPU_LTV_CAC.md) | ARPU·ARPPU, LTV/CAC 비율, 회수 기간(Payback Period), 공헌이익 |

## Track 3. 빈도주의 기초통계 검정 (`03-statistics/`, 6편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 0 | [00-핵심 확률분포 가이드](03-statistics/00-핵심_확률분포_가이드.md) | 이산(베르누이·이항·다항·포아송) · 연속(정규·베타·디리클레·감마) 분포 모양과 켤레 짝꿍 |
| 1 | [01-표본과 신뢰구간](03-statistics/01-표본과_신뢰구간.md) | 모집단·표본, 표준오차(SE), 중심극한정리(CLT), 95% 신뢰구간의 정확한 해석 |
| 2 | [02-가설검정과 p-value](03-statistics/02-가설검정과_p-value.md) | 귀무/대립가설, 1종·2종 오류($\alpha, \beta$), 검정력($1-\beta$), $p$-value 오해 바로잡기 |
| 3 | [03-평균 비교: t-검정과 ANOVA](03-statistics/03-평균_비교_t검정과_ANOVA.md) | 독립/대응 $t$-검정, Welch's $t$-test, 일원분산분석(ANOVA)과 $F$-통계량 |
| 4 | [04-범주와 비율 비교: 카이제곱 검정](03-statistics/04-범주와_비율_비교_카이제곱_검정.md) | 적합도 검정(SRM), 독립성 검정(2×2 분할표), 피셔 정확 검정 |
| 5 | [05-상관·회귀 기초와 다중 비교 함정](03-statistics/05-상관_회귀_기초와_다중비교.md) | 피어슨·스피어만 상관, 단순선형회귀와 $R^2$, 본페로니·FDR(BH) 다중비교 보정 |

## Track 4. 베이즈 통계 (`04-bayesian/`, 4편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-빈도주의 vs 베이즈, 그리고 베이즈 정리](04-bayesian/01-빈도주의_vs_베이즈와_베이즈_정리.md) | 사전확률·가능도·사후확률, 기저율 오류(Base Rate Fallacy) |
| 2 | [02-켤레 사전분포와 Beta-Binomial 업데이트](04-bayesian/02-켤레_사전분포와_Beta-Binomial_업데이트.md) | 베타 분포의 직관, 데이터 유입에 따른 순차적 사후 업데이트 |
| 3 | [03-신용구간과 베이즈 A/B 테스트](04-bayesian/03-신용구간과_베이즈_AB테스트.md) | 95% 신용구간(CrI), 승리 확률 $P(B > A)$, 기대 손실(Expected Loss) 의사결정 |
| 4 | [04-MCMC와 베이즈 모델링 직관](04-bayesian/04-MCMC와_베이즈_모델링_직관.md) | 마르코프 연쇄 몬테카를로(MCMC), HMC/NUTS, 계층적 베이즈(부분 풀링) |

## Track 5. 실험(A/B 테스트)과 인과 추론 (`05-causality/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-상관과 인과 — 교란변수와 DAG](05-causality/01-상관과_인과_교란변수와_DAG.md) | 교란·매개·충돌 변수, 백도어 기준, **온톨로지(OWL/SPARQL) × DAG 인과 구조** |
| 2 | [02-A/B 테스트 설계와 실패 패턴](05-causality/02-AB테스트_설계와_실패_패턴.md) | MDE·표본 수 산정, 피킹(Peeking), SRM, 노벨티/네트워크 간섭 효과 |
| 3 | [03-준실험 직관: DID와 매칭](05-causality/03-준실험_직관_DID와_매칭.md) | 이중차분법(DID)과 평행추세 가정, 성향점수 매칭(PSM) |

## Track 6. 다변량 분석과 차원 축소 (`06-multivariate/`, 4편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-공분산·상관행렬과 표준화](06-multivariate/01-공분산_상관행렬과_표준화.md) | 공분산 vs 상관계수, Z-score·Min-Max·Robust 스케일링 |
| 2 | [02-주성분 분석 (PCA)](06-multivariate/02-주성분_분석_PCA.md) | 고유값·설명분산·스크리 플롯, **임베딩 모델별 차원축소 영향(MRL·이방성)** |
| 3 | [03-다중회귀와 다중공선성·정규화](06-multivariate/03-다중회귀와_다중공선성_정규화.md) | 편회귀계수, VIF(분산팽창인자), Ridge(L2)·Lasso(L1)·ElasticNet |
| 4 | [04-군집화와 비선형 시각화: t-SNE·UMAP](06-multivariate/04-군집화와_비선형_시각화_tSNE_UMAP.md) | K-Means·DBSCAN·HDBSCAN, t-SNE vs UMAP, **텍스트 임베딩의 UMAP 활용** |

## Track 7. 머신러닝 핵심 (`07-machine_learning/`, 6편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-지도학습 뼈대: 손실함수·경사하강법](07-machine_learning/01-지도학습_뼈대와_손실함수_경사하강법.md) | MSE·MAE·Cross-Entropy, 경사하강법(SGD/Adam), 편향-분산 트레이드오프 |
| 2 | [02-로지스틱 회귀와 분류 평가지표](07-machine_learning/02-로지스틱_회귀와_분류_평가지표.md) | 시그모이드·오즈비, 혼동행렬, Precision/Recall/F1, ROC-AUC vs PR-AUC |
| 3 | [03-트리 모델과 앙상블: 랜덤포레스트·부스팅](07-machine_learning/03-트리_모델과_앙상블_랜덤포레스트_부스팅.md) | 지니·엔트로피, 배깅 vs 부스팅(XGBoost/LightGBM/CatBoost), **트리 × 온톨로지 혼합 설계** |
| 4 | [04-교차검증 · 하이퍼파라미터 · 데이터 누수](07-machine_learning/04-교차검증_하이퍼파라미터_데이터누수.md) | Stratified/Group/TimeSeries CV, Grid/Random/Bayesian 탐색, `Pipeline` 누수 차단 |
| 5 | [05-피처 엔지니어링과 전처리](07-machine_learning/05-피처_엔지니어링과_전처리.md) | 결측치·이상치, One-Hot/Target/Frequency 인코딩, 로그·시간·상호작용 피처 |
| 6 | [06-모델 해석(SHAP)과 실전 ML 워크플로우](07-machine_learning/06-모델_해석_SHAP과_실전_ML_워크플로우.md) | Permutation Importance, SHAP(전역·국소 해석), 드리프트 모니터링 |

## Track 8. 그래프(네트워크) 분석 (`08-graph_analysis/`, 2편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-그래프 기초와 중심성 지표](08-graph_analysis/01-그래프_기초와_중심성_지표.md) | Degree·Betweenness·Closeness·PageRank 중심성 4종 비교 |
| 2 | [02-커뮤니티 탐지와 경로 분석](08-graph_analysis/02-커뮤니티_탐지와_경로_분석.md) | Louvain/Leiden·모듈러리티($Q$), 최단경로(Dijkstra)·연결요소 |

## Track 9. 분석 결과·쿼리 리뷰 (`09-review/`, 1편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-SQL·파이썬 분석 결과 리뷰 체크리스트](09-review/01-SQL_파이썬_분석결과_리뷰_체크리스트.md) | 조인 뻥튀기·NULL 처리·시간대·생존자 편향·모수 확인 등 6대 리뷰 체크리스트 |

## Track 10. 실전 심화 주제 (`10-advanced/`, 4편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-검색 · 추천 · RAG 랭킹 평가지표](10-advanced/01-검색_추천_랭킹_평가지표.md) | Precision@K, Recall@K, MRR, MAP, NDCG@K |
| 2 | [02-시계열 예측과 이상 탐지](10-advanced/02-시계열_예측과_이상_탐지.md) | ARIMA·ETS·Prophet, Z-score/IQR·Isolation Forest, 시계열 검증(Walk-Forward) |
| 3 | [03-확률 보정 · 업리프트 모델링 · 밴딧](10-advanced/03-확률보정_업리프트_밴딧.md) | Platt/Isotonic 보정·ECE, T-Learner/X-Learner 업리프트, UCB·톰슨 샘플링 |
| 4 | [04-생존 분석: 카플란-마이어와 콕스 회귀](10-advanced/04-생존_분석_카플란마이어_콕스회귀.md) | 우측 중도절단(Right Censoring), Kaplan-Meier 곡선, Cox 비례위험모형 |

## Track 11. 지식그래프 ML (`11-kg_ml/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-지식그래프 임베딩 (KGE): TransE · RotatE](11-kg_ml/01-지식그래프_임베딩_TransE_RotatE.md) | TransE, DistMult, **ComplEx(복소 켤레)**, **RotatE(복소 회전)** 수식과 관계 표현력 |
| 2 | [02-그래프 신경망(GNN) 직관: GCN · GraphSAGE · GAT](11-kg_ml/02-그래프_신경망_GNN_직관.md) | 메시지 패싱, GCN·GraphSAGE·GAT·R-GCN 개별 수식과 원논문(arXiv) |
| 3 | [03-온톨로지 × ML 하이브리드 엔드투엔드 파이프라인](11-kg_ml/03-온톨로지_ML_하이브리드_파이프라인.md) | SHACL 검증 → OWL 추론 → OWA(`NaN`) 피처화 → 트리 모델 → 정책 가드레일 |

## Track 12. LLM · 에이전트 평가(Evals)의 통계학 (`12-eval_statistics/`, 2편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-모델 비교와 맥니마 검정 · 부트스트랩](12-eval_statistics/01-모델_비교와_맥니마_검정_부트스트랩.md) | 대응표본 McNemar 정확 이항검정, Paired Bootstrap 95% CI |
| 2 | [02-LLM 심판과 평가자 일치도: Cohen's Kappa · Krippendorff's Alpha](12-eval_statistics/02-LLM_심판과_평가자_일치도_카파.md) | 불균형 데이터 단순 일치율 함정, Cohen's Kappa, Krippendorff's Alpha |
