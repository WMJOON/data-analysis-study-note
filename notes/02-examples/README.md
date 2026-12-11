# 실습 예제 모음 (`notes/02-examples/`)

노트에서 다룬 수식과 개념을 **작은 가상 데이터로 실행한 결과·비교표·차트(`README.md`)**와 **실행 스크립트(`.py`)**를 예제별 폴더로 묶어 둔 미니 실습 모음입니다. 폴더에 들어가면 결과 해설과 차트를 바로 읽을 수 있습니다.

| 예제 폴더 (바로 읽기) | 실행 코드 | 다루는 개념 | 대응 노트 |
|---|---|---|---|
| [01. 카이제곱·베이즈 A/B·톰슨 샘플링](01-chi_square_bayesian/README.md) | [`01_chi_square_and_bayesian.py`](01-chi_square_bayesian/01_chi_square_and_bayesian.py) | 카이제곱 독립성·SRM, Beta-Binomial A/B, 톰슨 샘플링 | Track 3-04, Track 4-02~03, Track 10-03 |
| [02. PCA 분산 왜곡과 K-Means 실루엣](02-pca_clustering/README.md) | [`02_pca_and_clustering.py`](02-pca_clustering/02_pca_and_clustering.py) | 표준화 전/후 PCA 분산 왜곡 대조, PC1 로딩, K-Means 실루엣 | Track 6-01, 02, 04 |
| [03. ML 파이프라인과 변수 중요도](03-ml_pipeline_shap/README.md) | [`03_ml_pipeline_and_shap.py`](03-ml_pipeline_shap/03_ml_pipeline_and_shap.py) | 누수 없는 `Pipeline`, Stratified K-Fold, PR-AUC, Permutation Importance | Track 7-02, 04, 05, 06 |
| [04. 그래프 중심성과 커뮤니티 탐지](04-graph_centrality_community/README.md) | [`04_graph_centrality_and_community.py`](04-graph_centrality_community/04_graph_centrality_and_community.py) | 허브(`H1`) vs 브리지(`M`) 중심성 4종 비교, Louvain 커뮤니티 탐지 | Track 8-01, 02 |
| [05. 온톨로지→ML 하이브리드 파이프라인](05-ttl_to_ml_pipeline/README.md) | [`05_ttl_to_ml_pipeline.py`](05-ttl_to_ml_pipeline/05_ttl_to_ml_pipeline.py) | 온톨로지 전이 추론·OWA(`None`) 피처화 → 확률 예측 → 정책 가드레일 | Track 11-03 |
| [06. 평가 통계 (McNemar·Bootstrap·Kappa)](06-eval_mcnemar_kappa/README.md) | [`06_eval_mcnemar_and_kappa.py`](06-eval_mcnemar_kappa/06_eval_mcnemar_and_kappa.py) | McNemar 정확 이항검정, Paired Bootstrap 95% CI, Cohen's Kappa | Track 12-01, 02 |
| [07. 파라미터 변화 체감 예제](07-parameter_effects/README.md) | [`07_parameter_effects_demo.py`](07-parameter_effects/07_parameter_effects_demo.py) | Ridge `alpha`, 베이즈 사전 강도, PageRank `d`, 트리 `max_depth` 변화 | [파라미터 가이드](../../docs/04-알고리즘_파라미터_가이드.md) |
| [08. 자연어처리 (NLP)](08-natural_language_processing/README.md) | `01-intent_confusion` · `02-unsupervised_topic_clustering` | 인텐트 OLO·Fiedler 재배열·엔트로피, 비지도 토픽 군집화(DBSCAN 노이즈 분리) | Track 6-04, 7-02 |
| [09. 컴퓨터비전 (CV)](09-computer_vision/README.md) | `01-hierarchy_logit_adjustment` · `02-object_detection_tide` | 계층 오류·사후 로짓 보정, 객체 탐지 IoU·TIDE 6종 오류 분해 | Track 7-02, 비교표 13 |
| [10. 문서 AI (Document AI)](10-document_ai/README.md) | `01-ocr_slicing_confident_learning` · `02-ocr_cer_and_kie_pipeline` | OCR Error Slicing·Cleanlab, CER(S/D/I)·KIE(Exact vs ANLS)·SHACL 검증 | Track 7-02, 비교표 13 |
| [11. 시계열 · 생존 분석](11-time_series_and_survival/README.md) | `01-time_series_anomaly` · `02-survival_kaplan_meier` | 요일 계절성 제거 잔차 이상 탐지, 중도절단 포함 Kaplan-Meier 생존 곡선 | Track 10-02, 04 |

## 직접 실행 예시

```bash
# 표준 라이브러리만 쓰는 1, 5, 6, 7번은 패키지 설치 없이 바로 실행 가능
python3 notes/02-examples/01-chi_square_bayesian/01_chi_square_and_bayesian.py
python3 notes/02-examples/05-ttl_to_ml_pipeline/05_ttl_to_ml_pipeline.py
python3 notes/02-examples/06-eval_mcnemar_kappa/06_eval_mcnemar_and_kappa.py
python3 notes/02-examples/07-parameter_effects/07_parameter_effects_demo.py

# 나머지 실습에 필요한 패키지 설치 (가상환경 권장)
pip install numpy scikit-learn networkx shap
python3 notes/02-examples/02-pca_clustering/02_pca_and_clustering.py
python3 notes/02-examples/03-ml_pipeline_shap/03_ml_pipeline_and_shap.py
python3 notes/02-examples/04-graph_centrality_community/04_graph_centrality_and_community.py
python3 notes/02-examples/08-natural_language_processing/01_intent_confusion.py
python3 notes/02-examples/08-natural_language_processing/02_unsupervised_topic_clustering.py
python3 notes/02-examples/09-computer_vision/01_hierarchy_logit_adjustment.py
python3 notes/02-examples/09-computer_vision/02_object_detection_tide.py
python3 notes/02-examples/10-document_ai/01_ocr_slicing_confident_learning.py
python3 notes/02-examples/10-document_ai/02_ocr_cer_and_kie_pipeline.py
python3 notes/02-examples/11-time_series_and_survival/01_time_series_anomaly.py
python3 notes/02-examples/11-time_series_and_survival/02_survival_kaplan_meier.py
```
