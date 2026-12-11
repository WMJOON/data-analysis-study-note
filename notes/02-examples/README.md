# 실습 예제 모음 (`notes/02-examples/`)

노트에서 다룬 수식과 개념을 **작은 가상 데이터로 실행한 결과·비교표·차트**로 바로 읽고, 원하면 Python 스크립트로 숫자를 바꿔 직접 돌려볼 수 있는 미니 실습 모음입니다.

| 예제 문서 (바로 읽기) | 실행 코드 | 다루는 개념 | 대응 노트 |
|---|---|---|---|
| [01. 카이제곱·베이즈 A/B·톰슨 샘플링](01-카이제곱과_베이즈_AB_예제.md) | [`01_chi_square_and_bayesian.py`](01_chi_square_and_bayesian.py) | 카이제곱 독립성·SRM, Beta-Binomial A/B, 톰슨 샘플링 | Track 3-04, Track 4-02~03, Track 10-03 |
| [02. PCA 분산 왜곡과 K-Means 실루엣](02-PCA와_군집화_예제.md) | [`02_pca_and_clustering.py`](02_pca_and_clustering.py) | 표준화 전/후 PCA 분산 왜곡 대조, PC1 로딩, K-Means 실루엣 | Track 6-01, 02, 04 |
| [03. ML 파이프라인과 변수 중요도](03-ML_파이프라인과_변수중요도_예제.md) | [`03_ml_pipeline_and_shap.py`](03_ml_pipeline_and_shap.py) | 누수 없는 `Pipeline`, Stratified K-Fold, PR-AUC, Permutation Importance | Track 7-02, 04, 05, 06 |
| [04. 그래프 중심성과 커뮤니티 탐지](04-그래프_중심성과_커뮤니티_예제.md) | [`04_graph_centrality_and_community.py`](04_graph_centrality_and_community.py) | 허브(`H1`) vs 브리지(`M`) 중심성 4종 비교, Louvain 커뮤니티 탐지 | Track 8-01, 02 |
| [05. 온톨로지→ML 하이브리드 파이프라인](05-온톨로지_ML_하이브리드_예제.md) | [`05_ttl_to_ml_pipeline.py`](05_ttl_to_ml_pipeline.py) | 온톨로지 전이 추론·OWA(`None`) 피처화 → 확률 예측 → 정책 가드레일 | Track 11-03 |
| [06. 평가 통계 (McNemar·Bootstrap·Kappa)](06-평가통계_맥니마와_카파_예제.md) | [`06_eval_mcnemar_and_kappa.py`](06_eval_mcnemar_and_kappa.py) | McNemar 정확 이항검정, Paired Bootstrap 95% CI, Cohen's Kappa | Track 12-01, 02 |
| [07. 파라미터 변화 체감 예제](07-파라미터_변화_체감_예제.md) | [`07_parameter_effects_demo.py`](07_parameter_effects_demo.py) | Ridge `alpha`, 베이즈 사전 강도, PageRank `d`, 트리 `max_depth` 변화 | [파라미터 가이드](../../docs/04-알고리즘-파라미터-가이드.md) |

## 직접 실행 예시

```bash
# 표준 라이브러리만 쓰는 1, 5, 6, 7번은 패키지 설치 없이 바로 실행 가능
python3 notes/02-examples/01_chi_square_and_bayesian.py
python3 notes/02-examples/05_ttl_to_ml_pipeline.py
python3 notes/02-examples/06_eval_mcnemar_and_kappa.py
python3 notes/02-examples/07_parameter_effects_demo.py

# 나머지 실습에 필요한 패키지 설치 (가상환경 권장)
pip install numpy scikit-learn networkx shap
python3 notes/02-examples/02_pca_and_clustering.py
python3 notes/02-examples/03_ml_pipeline_and_shap.py
python3 notes/02-examples/04_graph_centrality_and_community.py
```
