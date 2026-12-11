---
title: 사례 03. RAG · 에이전트 Eval 검증 사례 (임베딩 압축 → 랭킹 → McNemar · Kappa)
category: 실무 통합 사례
order: 3
parent: "../README.md"
prev: "[사례 02. 온톨로지 기반 기업 리스크 ML](../02-ontology-risk-ml/README.md)"
next: "[사례 04. KGE · GNN 실제 성능과 실무 선택](../04-kg-ml-benchmark/README.md)"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 사례, RAG, 임베딩, NDCG, 맥니마검정, CohensKappa]
---

# 사례 03. RAG · 에이전트 Eval 검증 사례

> **질문:** 임베딩 차원을 1/3로 줄이고 프롬프트를 개편해 100문항 Eval 정답률이 `78% → 86%`가 됐다. 이 개선과 자동 LLM 심판을 믿어도 될까?
> **동봉 스크립트:** [`run_case.py`](run_case.py) (`python3 notes/03-cases/03-rag-eval/run_case.py`, 표준 라이브러리만 사용)
> **연결 개념:** [PCA·MRL 임베딩](../../01-concepts/06-multivariate/02-주성분_분석_PCA.md) · [UMAP 활용](../../01-concepts/06-multivariate/04-군집화와_비선형_시각화_tSNE_UMAP.md) · [랭킹 평가지표](../../01-concepts/10-advanced/01-검색_추천_랭킹_평가지표.md) · [맥니마·부트스트랩](../../01-concepts/12-eval-statistics/01-모델_비교와_맥니마_검정_부트스트랩.md) · [Cohen's Kappa](../../01-concepts/12-eval-statistics/02-LLM_심판과_평가자_일치도_카파.md)

---

## 1. 검증 4단계 파이프라인

```mermaid
flowchart LR
    classDef s fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef c fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef g fill:#ecfdf5,stroke:#059669,color:#065f46

    E1["1. 임베딩 압축<br>MRL 768D -> 256D<br>(RAG에 UMAP 금지!)"]:::s --> E2["2. 리트리버 검증<br>Recall@5 · NDCG@5 비교"]:::s
    E2 --> E3["3. 심판 신뢰도 게이트<br>사람 골든셋 vs LLM 심판<br>Cohen's κ = 0.71 (>=0.7)"]:::c
    E3 --> E4["4. 모델 우열 검정<br>McNemar p=0.039<br>Bootstrap 95% CI [+1%, +15%]"]:::g
```

---

## 2. 단계별 숫자 점검 결과

1. **임베딩 압축 (MRL vs UMAP 구분):**
   - MRL 지원 모델(`EmbeddingGemma 2` 등)이므로 실시간 RAG 검색 인덱스에는 UMAP 대신 **앞쪽 256차원 자르기 + L2 정규화** 적용.
   - 768D vs 256D 비교: `Recall@5` `0.92 → 0.91`(-1%p), `NDCG@5` `0.84 → 0.83`(-1%p)로 메모리 3배 절감 대비 품질 손실 미미.
   - *(UMAP 5D → HDBSCAN은 검색이 아니라 오프라인 문서 토픽 지도 탐색에만 별도 사용.)*
2. **LLM-as-a-Judge 심판 검증 (Cohen's $\kappa$):**
   - 사람 골든셋 100문항(Pass 90, Fail 10)과 대조 + A/B 순서 스왑 적용.
   - 단순 일치율 95%, 우연 일치율 82.8% → **$\kappa = 0.709$** (`≥ 0.70` 통과).
3. **프롬프트 A(78%) vs B(86%) 통계적 유의성 (McNemar + Paired Bootstrap):**
   - 100문항 중 답이 갈린 문항: A만 정답 `b = 2`, B만 정답 `c = 10` ($b + c = 12 < 25$).
   - 일반 카이제곱(오용)은 `p = 0.141`로 놓쳤지만, 대응표본 **맥니마 정확 이항검정 `p = 0.0386`** + **페어드 부트스트랩 95% CI `[+1.0%p, +15.0%p]`**(`0` 미포함)으로 **진짜 개선임을 확정**.

---

## 3. 실행 및 원문 레퍼런스

```bash
python3 notes/03-cases/03-rag-eval/run_case.py
```

- **LLM-as-a-Judge 편향·일치도 원문 (NeurIPS 2023):** Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* — [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
- **MRL 임베딩 차원 자르기 원문 (NeurIPS 2022):** Kusupati et al., *Matryoshka Representation Learning* — [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
- **UMAP 원문 (2018):** McInnes et al., *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction* — [arXiv:1802.03426](https://arxiv.org/abs/1802.03426)
- **분류기 통계 비교(McNemar's Test) 고전:** Dietterich (1998), *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms* — [Neural Computation](https://direct.mit.edu/neco/article/10/7/1895/6192/)
