# 실무 통합 사례집 (`notes/03-cases/`)

개념 노트(`01-concepts/`)에서 따로 배운 **지표 · 통계 · 베이즈 · 인과 · 다변량 · 머신러닝 · 온톨로지 · Eval** 기법들이 실제 문제 하나를 풀 때 **어떻게 순서대로 맞물려 돌아가는지** 보여주는 통합 사례집입니다.

| 번호 | 사례 | 핵심 문제 | 연결되는 개념 트랙 | 연결 실습 |
|---|---|---|---|---|
| **01** | [전환율 착시와 A/B 의사결정](01-전환율_착시와_AB_의사결정.md) | “개편 후 전체 전환율이 떨어졌는데 배포해야 할까?” | Track 1(비율·심슨) · Track 3(카이제곱) · Track 4(베이즈 A/B) · Track 5(SRM) | [01_chi_square_and_bayesian.py](../02-examples/01_chi_square_and_bayesian.py) |
| **02** | [온톨로지 기반 기업 리스크 ML](02-온톨로지_기반_기업리스크_ML.md) | “B2B 심사에서 ML 확률이 93%인데 왜 거절해야 하나?” | Track 7(트리·SHAP·누수) · Track 8(중심성) · Track 11(TTL→ML·가드레일) | [05_ttl_to_ml_pipeline.py](../02-examples/05_ttl_to_ml_pipeline.py) |
| **03** | [RAG · 에이전트 Eval 검증 사례](03-RAG_에이전트_Eval_검증_사례.md) | “리트리버·프롬프트를 고쳤는데 진짜 좋아졌는지 어떻게 증명하나?” | Track 6(MRL·PCA·UMAP) · Track 10(Recall@K·NDCG) · Track 12(McNemar·Kappa) | [06_eval_mcnemar_and_kappa.py](../02-examples/06_eval_mcnemar_and_kappa.py) |
