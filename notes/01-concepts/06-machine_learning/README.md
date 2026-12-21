# Track 7. 머신러닝 핵심 (`07-machine_learning/`)

> [개념 노트 전체 목차](../README.md) · **이전:** [Track 6. 다변량 분석과 차원 축소](../05-multivariate/README.md) · **다음:** [Track 8. 그래프(네트워크) 분석](../07-graph_analysis/README.md)
>
> 손실함수·경사하강법부터 분류 지표, 트리 앙상블(× 온톨로지), 누수 없는 교차검증, 피처 엔지니어링, SHAP 해석까지 실전 ML 뼈대를 다루는 트랙입니다.

## 수록 노트

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01. 지도학습 뼈대: 손실함수·경사하강법](01-지도학습_뼈대와_손실함수_경사하강법.md) | MSE·MAE·Cross-Entropy, SGD/Adam, 편향-분산 트레이드오프 |
| 2 | [02. 로지스틱 회귀와 분류 평가지표](02-로지스틱_회귀와_분류_평가지표.md) | 시그모이드·오즈비, 혼동행렬, Precision/Recall/F1, ROC-AUC vs PR-AUC |
| 3 | [03. 트리 모델과 앙상블: 랜덤포레스트·부스팅](03-트리_모델과_앙상블_랜덤포레스트_부스팅.md) | 지니·엔트로피, 배깅 vs 부스팅(XGBoost/LightGBM/CatBoost), 트리 × 온톨로지 |
| 4 | [04. 교차검증 · 하이퍼파라미터 · 데이터 누수](04-교차검증_하이퍼파라미터_데이터누수.md) | Stratified/Group/TimeSeries CV, 튜닝 전략, Pipeline 누수 차단 |
| 5 | [05. 피처 엔지니어링과 전처리](05-피처_엔지니어링과_전처리.md) | 이상치·분포 변환(Yeo-Johnson), 희귀/미관측 범주·인코딩, 주기성 시간, 타깃 역변환 함정, 불균형·피처 선택 |
| 6 | [06. 모델 해석(SHAP)과 실전 ML 워크플로우](06-모델_해석_SHAP과_실전_ML_워크플로우.md) | Permutation Importance, SHAP 전역·국소 해석, 드리프트 모니터링 |
| 7 | [07. 결측치 메커니즘과 보완 기술](07-결측치_메커니즘과_보완_기술.md) | MCAR·MAR·MNAR 진단, 단순/KNN/MICE/MissForest/다중 대치(Rubin's Rules), 시계열 보간, Native NaN |

## 연결 실습 · 사례 · 비교표

- [실습 03 — ML 파이프라인과 변수 중요도](../../02-examples/03-ml_pipeline_shap/README.md)
- [실습 07 — 파라미터 변화 체감 (트리 max_depth)](../../02-examples/07-parameter_effects/README.md)
- [실습 08 — 자연어처리(NLP) 인텐트 혼동행렬 재배열·엔트로피](../../02-examples/08-natural_language_processing/01-intent_confusion.md)
- [실습 09 — 컴퓨터비전(CV) 계층 오류 분해·사후 로짓 보정](../../02-examples/09-computer_vision/01-hierarchy_logit_adjustment.md)
- [실습 10 — 문서 분류(Document AI) OCR 슬라이싱·Confident Learning](../../02-examples/10-document_ai/01-ocr_slicing_confident_learning.md)
- [특성별 비교표 — 5. 지도학습 표형 ML](../../../docs/03-알고리즘_특성별_비교표.md#5-지도학습-표형-데이터-ml)
