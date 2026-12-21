# 개념 노트 전체 목차 (`notes/01-concepts/`)

> **상위 목차:** [README.md](../../README.md) · [학습 로드맵](../../docs/01-학습_로드맵.md) · [분석기법 용어 사전](../../docs/02-분석기법_용어사전.md) · [알고리즘 특성별 비교표](../../docs/03-알고리즘_특성별_비교표.md) · [파라미터 가이드](../../docs/04-알고리즘_파라미터_가이드.md)
>
> **구성:** `Track 1 ~ Track 10` 순수 원리·이론 **42편** + `Track 11 ~ Track 14` 비즈니스 모델링 이론 **7편 작성 / 28편 계획** — 확률분포에서 출발해 빈도주의 통계·베이즈·인과추론·다변량·머신러닝·그래프·심화 모델(생존분석·시계열·밴딧)·지식그래프 ML·LLM 평가 통계까지 쌓은 뒤, 미시경제학·관리회계·경영과학·사업 전략으로 **통계적 근거를 사업적 의사결정으로 전환**합니다. *(비즈니스 지표 읽기·설계·리뷰 실무 예제는 [notes/02-examples/](../02-examples/README.md)로 분리했습니다.)*

---

## Track 1. 확률분포 (`01-distributions/`, 6편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-이산 확률분포 — 성공 · 범주 · 빈도 · 순위](01-distributions/01-이산_분포_성공_범주_빈도.md) | 베르누이 · 이항 · 기하 · 초기하 · 범주형 · 다항 · 포아송 · 음이항 · 지프(Zipf) |
| 2 | [02-연속 확률분포와 베이즈 켤레쌍](01-distributions/02-연속_분포와_베이즈_켤레쌍.md) | 균등 · 정규 · 베타 · 디리클레 · 감마 · 역감마와 5대 베이즈 켤레 짝꿍 |
| 3 | [03-검정 통계량 분포 — z · t · 카이제곱 · F](01-distributions/03-검정_통계량_분포.md) | 표준정규($z$), 스튜던트 $t$, 카이제곱($\chi^2$), $F$ 분포와 자유도(df) 직관 |
| 4 | [04-생존 · 대기시간 · 롱테일 · 극단값 분포](01-distributions/04-생존_대기시간_롱테일_분포.md) | 지수 · 와이블 · 로그-로지스틱(비단조 위험률) · 로그정규 · 파레토 · 검벨(Gumbel) |
| 5 | [05-다변량 · 혼합 · ML 정규화 분포](01-distributions/05-다변량_혼합_ML_분포.md) | 다변량 정규(MVN) · 가우시안 혼합(GMM) · 라플라스(Lasso L1) · 코시(Half-Cauchy) |
| 6 | [06-분포 관계도와 실무 선택 가이드](01-distributions/06-분포_관계도와_선택_가이드.md) | 데이터 형태별 분포 선택 결정 트리, 5대 가족 계보도 |

## Track 2. 빈도주의 기초통계 검정 (`02-statistics/`, 5편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-표본과 신뢰구간](02-statistics/01-표본과_신뢰구간.md) | 모집단·표본, 표준오차(SE), 중심극한정리(CLT), 95% 신뢰구간의 정확한 해석 |
| 2 | [02-가설검정과 p-value](02-statistics/02-가설검정과_p-value.md) | 귀무/대립가설, 1종·2종 오류($\alpha, \beta$), 검정력($1-\beta$), $p$-value 오해 바로잡기 |
| 3 | [03-평균 비교: t-검정과 ANOVA](02-statistics/03-평균_비교_t검정과_ANOVA.md) | 독립/대응 $t$-검정, Welch's $t$-test, 일원분산분석(ANOVA)과 $F$-통계량 |
| 4 | [04-범주와 비율 비교: 카이제곱 검정](02-statistics/04-범주와_비율_비교_카이제곱_검정.md) | 적합도 검정(SRM), 독립성 검정(2×2 분할표), 피셔 정확 검정 |
| 5 | [05-상관·회귀 기초와 다중 비교 함정](02-statistics/05-상관_회귀_기초와_다중비교.md) | 피어슨·스피어만 상관, 단순선형회귀와 $R^2$, 본페로니·FDR(BH) 다중비교 보정 |

## Track 3. 베이즈 통계 (`03-bayesian/`, 4편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-빈도주의 vs 베이즈, 그리고 베이즈 정리](03-bayesian/01-빈도주의_vs_베이즈와_베이즈_정리.md) | 사전확률·가능도·사후확률, 기저율 오류(Base Rate Fallacy) |
| 2 | [02-켤레 사전분포와 Beta-Binomial 업데이트](03-bayesian/02-켤레_사전분포와_Beta-Binomial_업데이트.md) | 4대 켤레 짝꿍표, 베타 분포 모양 비교, 사후분포 이동·수축 업데이트 |
| 3 | [03-신용구간과 베이즈 A/B 테스트](03-bayesian/03-신용구간과_베이즈_AB테스트.md) | 95% 신용구간(CrI), 승리 확률 $P(B > A)$, 기대 손실(Expected Loss) 의사결정 |
| 4 | [04-MCMC와 베이즈 모델링 직관](03-bayesian/04-MCMC와_베이즈_모델링_직관.md) | 마르코프 연쇄 몬테카를로(MCMC), HMC/NUTS, 계층적 베이즈(부분 풀링) |

## Track 4. 실험(A/B 테스트)과 인과 추론 (`04-causality/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-상관과 인과 — 교란변수와 DAG](04-causality/01-상관과_인과_교란변수와_DAG.md) | 교란·매개·충돌 변수, 백도어 기준, **온톨로지(OWL/SPARQL) × DAG 인과 구조** |
| 2 | [02-A/B 테스트 설계와 실패 패턴](04-causality/02-AB테스트_설계와_실패_패턴.md) | MDE·표본 수 산정, 피킹(Peeking), SRM, 노벨티/네트워크 간섭 효과 |
| 3 | [03-준실험 직관: DID와 매칭](04-causality/03-준실험_직관_DID와_매칭.md) | 이중차분법(DID)과 평행추세 가정, 성향점수 매칭(PSM) |

## Track 5. 다변량 분석과 차원 축소 (`05-multivariate/`, 4편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-공분산·상관행렬과 표준화](05-multivariate/01-공분산_상관행렬과_표준화.md) | 공분산 vs 상관계수, Z-score·Min-Max·Robust 스케일링 |
| 2 | [02-주성분 분석 (PCA)](05-multivariate/02-주성분_분석_PCA.md) | 고유값·설명분산·스크리 플롯, **임베딩 모델별 차원축소 영향(MRL·이방성)** |
| 3 | [03-다중회귀와 다중공선성·정규화](05-multivariate/03-다중회귀와_다중공선성_정규화.md) | 편회귀계수, VIF(분산팽창인자), Ridge(L2)·Lasso(L1)·ElasticNet |
| 4 | [04-군집화와 비선형 시각화 (K-Means · t-SNE · UMAP)](05-multivariate/04-군집화와_비선형_시각화_tSNE_UMAP.md) | K-Means·엘보우·실루엣, t-SNE·UMAP 주의점 |

## Track 6. 머신러닝 핵심 (`06-machine_learning/`, 7편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-지도학습 뼈대와 손실함수·경사하강법](06-machine_learning/01-지도학습_뼈대와_손실함수_경사하강법.md) | MSE·MAE·Log Loss, 경사하강법, 편향-분산 트레이드오프 |
| 2 | [02-로지스틱 회귀와 분류 평가지표](06-machine_learning/02-로지스틱_회귀와_분류_평가지표.md) | Precision·Recall·F1·ROC/PR-AUC, 혼동행렬 Matrix Seriation 8종·에러 진단 5종 |
| 3 | [03-트리 모델과 앙상블: 랜덤포레스트·부스팅](06-machine_learning/03-트리_모델과_앙상블_랜덤포레스트_부스팅.md) | 결정트리, 배깅(Random Forest) vs 부스팅(XGBoost·LightGBM·CatBoost) |
| 4 | [04-교차검증·하이퍼파라미터·데이터 누수](06-machine_learning/04-교차검증_하이퍼파라미터_데이터누수.md) | Stratified/TimeSeries/Group K-Fold, 5대 데이터 누수 방지 |
| 5 | [05-피처 엔지니어링과 전처리](06-machine_learning/05-피처_엔지니어링과_전처리.md) | 결측치·인코딩·타깃 인코딩·불균형 처리, sklearn `Pipeline` |
| 6 | [06-모델 해석(SHAP)과 실전 ML 워크플로우](06-machine_learning/06-모델_해석_SHAP과_실전_ML_워크플로우.md) | Permutation Importance, SHAP(Shapley Value), 실전 ML 체크리스트 |
| 7 | [07-결측치 메커니즘과 보완 기술](06-machine_learning/07-결측치_메커니즘과_보완_기술.md) | MCAR·MAR·MNAR, KNN·MICE·MissForest·다중 대치(Rubin's Rules), 시계열 보간, 트리 Native NaN |

## Track 7. 그래프(네트워크) 분석 (`07-graph_analysis/`, 2편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-그래프 기초와 중심성 지표](07-graph_analysis/01-그래프_기초와_중심성_지표.md) | Degree · Betweenness · Closeness · PageRank |
| 2 | [02-커뮤니티 탐지와 경로 분석](07-graph_analysis/02-커뮤니티_탐지와_경로_분석.md) | 연결 요소, 모듈성(Louvain/Leiden), 최단 경로·전파 분석 |

## Track 8. 실전 심화 주제 (`08-advanced/`, 5편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-검색 · 추천 · RAG 랭킹 평가지표](08-advanced/01-검색_추천_랭킹_평가지표.md) | Recall@K · MRR · NDCG@K |
| 2 | [02-시계열 예측과 이상 탐지](08-advanced/02-시계열_예측과_이상_탐지.md) | STL · ARIMA · Prophet · Isolation Forest |
| 3 | [03-확률 보정 · 업리프트 모델링 · 밴딧](08-advanced/03-확률보정_업리프트_밴딧.md) | Calibration(ECE/Brier), Uplift Modeling, Thompson Sampling |
| 4 | [04-생존 분석 (Kaplan-Meier · Cox 회귀)](08-advanced/04-생존_분석_카플란마이어_콕스회귀.md) | 중도절단(Censoring), Kaplan-Meier, Cox 비례위험모형 *(Track 1-04 지수·와이블 연결)* |
| 5 | [05-추천 시스템 알고리즘 지도](08-advanced/05-추천_시스템_알고리즘_지도.md) | 협업 필터링·행렬 분해·Learning to Rank·Two-Tower·밴딧, 후보 생성→랭킹→리랭킹 |

## Track 9. 지식그래프 ML (`09-kg_ml/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-지식그래프 임베딩 (TransE · RotatE)](09-kg_ml/01-지식그래프_임베딩_TransE_RotatE.md) | 트리플 스코어 함수, Negative Sampling, Hits@K · MRR |
| 2 | [02-그래프 신경망 (GNN) 직관](09-kg_ml/02-그래프_신경망_GNN_직관.md) | 메시지 패싱, GCN · GraphSAGE · GAT, Over-smoothing |
| 3 | [03-온톨로지 × ML 하이브리드 파이프라인](09-kg_ml/03-온톨로지_ML_하이브리드_파이프라인.md) | OWL 추론·OWA 피처화, SHACL 정책 가드레일 결합 |

## Track 10. LLM · 에이전트 평가 통계 (`10-eval_statistics/`, 3편)

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-모델 비교와 맥니마 검정 · 부트스트랩](10-eval_statistics/01-모델_비교와_맥니마_검정_부트스트랩.md) | 짝지은 문항 McNemar 검정, Paired Bootstrap 95% 신뢰구간 |
| 2 | [02-LLM 심판과 평가자 일치도 (카파)](10-eval_statistics/02-LLM_심판과_평가자_일치도_카파.md) | Cohen's Kappa, Krippendorff's Alpha, LLM-as-a-Judge 편향 보정 |
| 3 | [03-데이터셋 분포 검증과 평가셋 크기 설계](10-eval_statistics/03-데이터셋_분포_검증과_평가셋_크기_설계.md) | 검정력 분석(MDE·최소 문항 수), KS-검정, PSI 드리프트, 적대적 검증(AUC) |

---

# 비즈니스 모델링 트랙 (Track 11 ~ 14)

> 통계·ML 트랙이 "무엇이 일어났고 무엇이 일어날까"에 답한다면, 이 4개 트랙은 "그래서 얼마를 벌고, 무엇을 선택해야 하나"에 답합니다. 학습 순서는 **Track 12 → 11 → 13 → 14**를 권합니다.

```mermaid
flowchart LR
    S["데이터·통계<br/>Track 1~5<br/>관측·추정·인과 검증"] --> D
    M["머신러닝·AI<br/>Track 6~10<br/>예측·분류·평가"] --> D
    E["미시경제학<br/>Track 11<br/>수요·공급·가격"] --> D
    A["관리회계·재무<br/>Track 12<br/>원가·수익성·투자"] --> D
    O["경영과학<br/>Track 13<br/>최적화·자원 배분"] --> D
    B["사업 전략<br/>Track 14<br/>시장·경쟁·가치 이동"] --> D
    D["Business Decision Making<br/>통계적 근거 → 사업적 의사결정"]
```

## Track 11. 미시경제학 (`11-microeconomics/`, 작성 예정 0/6)

[트랙 안내](11-microeconomics/README.md) — 효용과 소비자 선택 · 수요와 공급(가격·교차탄력성) · 생산과 비용 · 시장구조(HHI) · 가격 전략(WTP·가격차별) · 플랫폼 경제학 *(연결 실습: [예제 16 양면시장](../02-examples/16-two_sided_market/README.md))*

## Track 12. 관리회계와 재무 모델링 (`12-managerial_accounting/`, 7편) — 최우선

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01-재무제표의 구조](12-managerial_accounting/01-재무제표의_구조.md) | 손익계산서·재무상태표·현금흐름표, 발생주의 vs 현금주의, 선수수익 |
| 2 | [02-원가 구조](12-managerial_accounting/02-원가_구조.md) | 고정비·변동비·계단식 고정비, 직접비·간접비, 관련원가·매몰원가·기회비용 |
| 3 | [03-CVP 분석](12-managerial_accounting/03-CVP_분석.md) | 공헌이익, 손익분기점, 안전한계, 영업레버리지(DOL) |
| 4 | [04-원가 배분과 ABC](12-managerial_accounting/04-원가_배분과_ABC.md) | 활동기준원가계산, Cost Driver, 요금제별 수익성 왜곡 |
| 5 | [05-단위경제성](12-managerial_accounting/05-단위경제성.md) | 공헌이익 기준 LTV, 할인 LTV, LTV/CAC, CAC 회수기간 |
| 6 | [06-투자 타당성](12-managerial_accounting/06-투자_타당성.md) | ROI·NPV·IRR·회수기간, NPV vs IRR 충돌 |
| 7 | [07-재무 예측](12-managerial_accounting/07-재무_예측.md) | Driver-based Modeling, 민감도·시나리오 분석 |

## Track 13. 경영과학과 운영연구 (`13-operations_research/`, 작성 예정 0/8)

[트랙 안내](13-operations_research/README.md) — 최적화 문제의 구조 · 선형계획법(쌍대성·잠재가격) · 정수계획법(MILP) · 비선형 최적화(KKT) · 다목적 최적화(파레토) · 대기행렬(Little's Law·M/M/c) · 의사결정 이론(EVPI·EVSI) · 시스템 다이내믹스 *(연결 실습: [예제 17 서비스 자원 배분](../02-examples/17-service_resource_allocation/README.md))*

## Track 14. 사업 전략과 경제적 가치 (`14-business_strategy/`, 작성 예정 0/7)

[트랙 안내](14-business_strategy/README.md) — 가치 창출과 가치 획득 · 비즈니스 모델 분류 · 가치사슬과 이익 풀 · 가치 이동 · 경쟁우위 · TAM·SAM·SOM · 유인 구조(주인-대리인·메커니즘 디자인)
