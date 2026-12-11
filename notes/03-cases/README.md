# 실무 통합 사례집 (`notes/03-cases/`)

각 사례 폴더는 **해설 글(`README.md`) + 원문 논문·공식 레퍼런스 링크 + 바로 실행 가능한 스크립트(`run_case.py`)**를 한 묶음으로 제공합니다.

| 번호 | 사례 폴더 | 핵심 문제 | 동봉 스크립트 | 주요 원문 레퍼런스 |
|---|---|---|---|---|
| **01** | [01-ab_decision/](01-ab_decision/README.md) | “개편 후 전체 전환율이 떨어졌는데 배포해야 할까?” | [`run_case.py`](01-ab_decision/run_case.py) | Microsoft ExP SRM (KDD 2019), VWO Bayesian A/B |
| **02** | [02-ontology_risk_ml/](02-ontology_risk_ml/README.md) | “B2B 심사에서 ML 확률이 93%인데 왜 거절해야 하나?” | [`run_case.py`](02-ontology_risk_ml/run_case.py) | W3C OWL 2·SHACL, SHAP (NeurIPS 2017), R-GCN |
| **03** | [03-rag_eval/](03-rag_eval/README.md) | “리트리버·프롬프트를 고쳤는데 진짜 좋아졌는지 어떻게 증명하나?” | [`run_case.py`](03-rag_eval/run_case.py) | LLM-as-a-Judge (NeurIPS 2023), MRL, UMAP, Dietterich (1998) |
| **04** | [04-kg_ml_benchmark/](04-kg_ml_benchmark/README.md) | “KGE·GNN 수식은 좋은데 실제 벤치마크 정확도와 연산 비용은?” | [`run_case.py`](04-kg_ml_benchmark/run_case.py) | RotatE (ICLR 2019), Ruffinelli (ICLR 2020), ComplEx, GraphSAGE, R-GCN |
