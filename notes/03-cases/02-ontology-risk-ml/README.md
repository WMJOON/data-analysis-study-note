---
title: 사례 02. 온톨로지 기반 기업 리스크 ML (TTL → LightGBM → 정책 가드레일)
category: 실무 통합 사례
order: 2
parent: "../README.md"
prev: "[사례 01. 전환율 착시와 A/B 의사결정](../01-ab-decision/README.md)"
next: "[사례 03. RAG · 에이전트 Eval 검증 사례](../03-rag-eval/README.md)"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 사례, 온톨로지, 머신러닝, 트리모델, SHAP, 가드레일]
---

# 사례 02. 온톨로지 기반 기업 리스크 ML

> **질문:** B2B 계약 심사 모델이 `CorpA`의 승인 확률을 **93.7%**로 예측했다. 자동 승인해도 될까?
> **동봉 스크립트:** [`run_case.py`](run_case.py) (`python3 notes/03-cases/02-ontology-risk-ml/run_case.py`, 표준 라이브러리만 사용)
> **연결 개념:** [트리·앙상블](../../01-concepts/07-machine-learning/03-트리_모델과_앙상블_랜덤포레스트_부스팅.md) · [교차검증·누수](../../01-concepts/07-machine-learning/04-교차검증_하이퍼파라미터_데이터누수.md) · [SHAP 해석](../../01-concepts/07-machine-learning/06-모델_해석_SHAP과_실전_ML_워크플로우.md) · [중심성](../../01-concepts/08-graph-analysis/01-그래프_기초와_중심성_지표.md) · [온톨로지×ML 파이프라인](../../01-concepts/11-kg-ml/03-온톨로지_ML_하이브리드_파이프라인.md)

---

## 1. 문제 상황

기업 재무·결제 테이블만 학습한 ML 모델은 `CorpA`(연매출 120억, 연체 0회)에게 **승인 확률 93.7%**를 주었다.
하지만 기업 지배구조 지식그래프(TTL)에는 `CorpB --ownedBy--> CorpA --ownedBy--> HoldCoX(제재 기업)` 관계가 기록되어 있었다.

---

## 2. 하이브리드 파이프라인 적용 결과

```mermaid
flowchart TB
    classDef o fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef m fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef r fill:#fef2f2,stroke:#dc2626,color:#991b1b
    classDef g fill:#ecfdf5,stroke:#059669,color:#065f46

    TTL["1. 지배구조 TTL<br>CorpB -> CorpA -> HoldCoX(제재)"]:::o --> Infer["2. 전이 공리 추론 (ownedBy+)<br>CorpA·CorpB 모두 제재 계열 판별"]:::o
    Infer --> Feat["3. 피처 평탄화 (SPARQL OPTIONAL)<br>CorpB 매출 미확인 -> 0이 아닌 NaN 유지"]:::m
    Feat --> ML["4. ML 확률 예측 + SHAP<br>CorpA 93.7% / CorpB 55.0% / CorpC 91.3%"]:::m
    ML --> Guard["5. 사후 정책 가드레일 (SHACL/규칙)"]:::r
    Guard -->|"제재 계열"| Rej["CorpA·CorpB: REJECT (정책 차단)"]:::r
    Guard -->|"규칙 통과"| App["CorpC: APPROVE (91.3%)"]:::g
```

| 대상 기업 | 연매출(OWA) | 전이 추론(제재 모회사) | ML 승인 확률 | 최종 판정 | 핵심 포인트 |
|---|---|---|---|---|---|
| **CorpA** | 120억 | **True** (`HoldCoX`) | 93.7% | **REJECT (정책 차단)** | 확률이 높아도 결정론적 법규·정책이 우선 |
| **CorpB** | `None` *(미확인)* | **True** (`HoldCoX`) | 55.0% | **REJECT (정책 차단)** | 매출 `None`을 `0`으로 채우지 않고 OWA 보존 + 2-홉 전이 추론 |
| **CorpC** | 85억 | False (`HoldCoY`) | 91.3% | **APPROVE** | 규칙 통과 후 ML 확률 기준 승인 |

---

## 3. 실행 및 원문 레퍼런스

```bash
python3 notes/03-cases/02-ontology-risk-ml/run_case.py
```

- **OWL 2 공리·전이 추론 표준:** W3C, *OWL 2 Web Ontology Language Primer* — [w3.org/TR/owl2-primer](https://www.w3.org/TR/owl2-primer/)
- **SHACL 검증 표준:** W3C, *Shapes Constraint Language (SHACL)* — [w3.org/TR/shacl](https://www.w3.org/TR/shacl/)
- **SHAP 모델 해석 원문 (NeurIPS 2017):** Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* — [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
- **트리 모델 단조 제약 공식 가이드:** XGBoost Docs, *Monotonic Constraints* — [xgboost.readthedocs.io](https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html)
- **지식그래프 R-GCN 원문 (ESWC 2018):** Schlichtkrull et al., *Modeling Relational Data with Graph Convolutional Networks* — [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
