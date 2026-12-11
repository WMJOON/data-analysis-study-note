---
title: 05. 온톨로지(전이추론·OWA) → ML 확률 예측 → 정책 가드레일 예제
category: 실행 결과 해설 예제
parent: "../README.md"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 온톨로지, 전이추론, OWA, 하이브리드ML, 정책가드레일]
---

# 05. 온톨로지(전이추론·OWA) → ML 확률 예측 → 정책 가드레일 예제

> **상위 목차:** [02-examples/README.md](../README.md) · **실행 스크립트:** [`05_ttl_to_ml_pipeline.py`](05_ttl_to_ml_pipeline.py)
>
> **대응 노트:** [온톨로지 × ML 하이브리드 파이프라인](../../01-concepts/11-kg_ml/03-온톨로지_ML_하이브리드_파이프라인.md) · **관련 사례:** [사례 02 — 온톨로지+트리 리스크 심사](../../03-cases/02-ontology_risk_ml/README.md)

---

## 지식그래프 구조 (소유 체인 + 제재 상태)

```mermaid
flowchart LR
    CorpB["CorpB (매출: None / OWA)"] -->|ownedBy| CorpA["CorpA (매출: 120억)"]
    CorpA -->|ownedBy| HoldCoX["HoldCoX (status: Sanctioned)"]
    CorpC["CorpC (매출: 85억)"] -->|ownedBy| HoldCoY["HoldCoY (status: Clean)"]
```

- `CorpB`는 직접 `HoldCoX`에 연결되어 있지 않다(2-hop 관계: `CorpB → CorpA → HoldCoX`).
- `CorpB`의 연매출 트리플은 그래프에 없다 → **열린 세계 가정**(OWA)에 따라 `0`이 아니라 **`None`**(미확인)으로 유지한다.

---

## 엔드투엔드 실행 결과 비교

온톨로지 추론 피처 생성 → ML 승인 확률 예측 → 사후 정책 가드레일(SHACL/OWL 규칙)을 순서대로 통과시킨 결과다.

| 기업 | 업종 (롤업) | 연매출 | 연체 횟수 | 전이 추론 (`제재 모회사`) | ML 승인 확률 | **최종 결정** | 사유 |
|---|---|---|---|---|---|---|---|
| **`CorpA`** | `B2B_SaaS` (`Software`) | `120억` | `0` | **`True`** *(1-hop)* | **`93.7%`** | **`REJECT` (정책 차단)** | 확률은 높으나 제재 모회사(`HoldCoX`) 소속 |
| **`CorpB`** | `B2B_SaaS` (`Software`) | **`None`** *(OWA)* | `1` | **`True`** *(2-hop)* | `55.0%` | **`REJECT` (정책 차단)** | 2-hop 전이 추론으로 제재 모회사 소속 탐지 |
| **`CorpC`** | `Consumer_App` (`Software`) | `85억` | `0` | `False` | **`91.3%`** | **`APPROVE`** | 정책 위반 없음 + ML 확률 기준(70%) 통과 |

---

## 이 예제가 보여주는 하이브리드 3대 설계 원칙

1. **전이 추론(`ownedBy+`)으로 숨은 리스크 포착:** 단순 테이블 조인만 하면 1-hop(`CorpA`)만 잡히거나 조인 깊이를 매번 하드코딩해야 한다. 온톨로지 전이 공리는 `CorpB`처럼 2-hop 이상 떨어진 계열사도 자동으로 제재 대상으로 묶어낸다.
2. **OWA(`None`) 보존 — "모름"을 "0"으로 뭉개지 않기:** `CorpB`의 매출이 기록되지 않았다고 `0원`으로 채우면 모델이 "매출이 0원인 부실 기업"으로 오해한다. `None` 그대로 넘겨 트리 모델(LightGBM/XGBoost)이 결측 자체를 별도 분기로 처리하게 해야 한다.
3. **확률(ML)과 규제(정책)의 역할 분리:** `CorpA`는 재무가 탄탄해 ML 승인 확률이 **`93.7%`**로 나온다. 하지만 "제재 대상 계열사는 무조건 거절"이라는 결정적 규칙은 ML 가중치에 섞는 것이 아니라 **사후 정책 가드레일**(SHACL/OWL)로 분리해 100% 보장해야 한다.

---

### 직접 실행해보기
```bash
python3 notes/02-examples/05-ttl_to_ml_pipeline/05_ttl_to_ml_pipeline.py
```
