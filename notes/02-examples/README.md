# Python 미니 실습 모음 (`notes/02-examples/`)

노트에서 다룬 수식과 개념을 **작은 가상 데이터로 직접 실행하며 숫자로 체감**하기 위한 미니 실습 스크립트 모음입니다.

| 파일 | 다루는 개념 | 대응 노트 | 필요 패키지 |
|---|---|---|---|
| [01_chi_square_and_bayesian.py](01_chi_square_and_bayesian.py) | 카이제곱 독립성·적합도(SRM), Beta-Binomial A/B, 톰슨 샘플링 | Track 3-04, Track 4-02~03, Track 10-03 | **표준 라이브러리만** (설치 불필요) |
| [02_pca_and_clustering.py](02_pca_and_clustering.py) | 표준화 전/후 PCA 분산 왜곡 대조, 스크리 플롯, K-Means 실루엣 | Track 6-01, 02, 04 | `numpy`, `scikit-learn` |
| [03_ml_pipeline_and_shap.py](03_ml_pipeline_and_shap.py) | 누수 없는 `Pipeline`, Stratified K-Fold, PR-AUC, Permutation Importance (+SHAP) | Track 7-02, 04, 05, 06 | `numpy`, `scikit-learn` *(선택: `shap`)* |
| [04_graph_centrality_and_community.py](04_graph_centrality_and_community.py) | 허브(H1) vs 브리지(M) 중심성 4종 비교, Louvain 커뮤니티 탐지 | Track 8-01, 02 | `networkx` |
| [05_ttl_to_ml_pipeline.py](05_ttl_to_ml_pipeline.py) | 온톨로지 전이 추론·OWA(`None`) 피처화 → 확률 예측 → 정책 가드레일 | Track 11-03 | **표준 라이브러리만** |
| [06_eval_mcnemar_and_kappa.py](06_eval_mcnemar_and_kappa.py) | McNemar 검정, Paired Bootstrap 95% CI, Cohen's Kappa | Track 12-01, 02 | **표준 라이브러리만** |
| [07-파라미터 변화 체감 예제](07-파라미터_변화_체감_예제.md) ([코드](07_parameter_effects_demo.py)) | Ridge `alpha`, 베이즈 사전 강도, PageRank `d`, 트리 `max_depth` 변화 결과·차트 | [파라미터 가이드](../../docs/04-알고리즘-파라미터-가이드.md) | **문서로 바로 읽기** + 실행 가능 |

## 실행 예시

```bash
# 표준 라이브러리만 쓰는 1, 5, 6, 7번은 바로 실행 가능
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
