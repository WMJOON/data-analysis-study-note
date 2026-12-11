---
title: 사례 04. KGE · GNN 실제 성능과 실무 선택 (FB15k-237 벤치마크 & 연산 비용)
category: 실무 통합 사례
order: 4
parent: "../README.md"
prev: "[사례 03. RAG · 에이전트 Eval 검증 사례](../03-rag_eval/README.md)"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 사례, KGE, GNN, 벤치마크, FB15k-237, RotatE, ComplEx, 성능]
---

# 사례 04. KGE · GNN 실제 성능과 실무 선택

> **질문:** TransE · DistMult · ComplEx · RotatE · GNN 수식은 다 우아해 보이는데, 실제 벤치마크 정확도와 속도·메모리는 어느 정도이고 실무에서는 무엇을 골라야 할까?
> **동봉 스크립트:** [`run_case.py`](run_case.py) (`python3 notes/03-cases/04-kg_ml_benchmark/run_case.py`, 표준 라이브러리만 사용)
> **연결 개념:** [지식그래프 임베딩(KGE)](../../01-concepts/11-kg_ml/01-지식그래프_임베딩_TransE_RotatE.md) · [그래프 신경망(GNN)](../../01-concepts/11-kg_ml/02-그래프_신경망_GNN_직관.md) · [온톨로지×ML 파이프라인](../../01-concepts/11-kg_ml/03-온톨로지_ML_하이브리드_파이프라인.md)

---

## 1. 예측 정확도의 현실: FB15k-237 벤치마크

표준 링크 예측 벤치마크 **FB15k-237** *(개체 약 1.5만 개, 관계 237개, 쉬운 역관계 누수 제거)* 기준 결과입니다 (Sun et al., ICLR 2019):

| 모델 | 벡터 공간 | MRR ↑ | Hits@10 ↑ | Hits@1 (1등 적중) ↑ |
|---|---|---|---|---|
| **TransE** | 실수 ($\mathbb{R}^d$) | `0.294` | `46.5%` | — |
| **DistMult** | 실수 ($\mathbb{R}^d$) | `0.241` | `41.9%` | — |
| **ComplEx** | 복소수 ($\mathbb{C}^d$) | `0.247` | `42.8%` | — |
| **ConvE** | 2D 합성곱 | `0.325` | `50.1%` | — |
| **RotatE** | 복소수 ($\mathbb{C}^d$) | **`0.338`** | **`53.3%`** | **`24.1%`** |

```mermaid
xychart-beta
    title "FB15k-237 링크 예측 성능 비교 (MRR×100 막대 vs Hits@10 % 선)"
    x-axis ["TransE", "DistMult", "ComplEx", "ConvE", "RotatE"]
    y-axis "점수 (%)" 0 --> 60
    bar [29.4, 24.1, 24.7, 32.5, 33.8]
    line [46.5, 41.9, 42.8, 50.1, 53.3]
```

### 실무자가 반드시 알아야 할 2가지 현실
1. **자동 확정용이 아니라 “후보 추천기” 수준:** 최고 수준 모델도 **1등 정답률(Hits@1)은 24%, 상위 10개 적중(Hits@10)은 53%** 수준이다. 온톨로지 정본에 자동으로 밀어 넣으면 그래프가 오염되므로, **“Top-10 후보 추천 → SHACL/OWL 검증 + 사람 승인(HITL)”** 용도로 써야 한다.
2. **수식보다 학습법이 더 클 수 있다 (Ruffinelli et al., ICLR 2020):**
   - 공정한 조건(최신 Cross-Entropy 손실, Negative Sampling, N3 정규화, 하이퍼파라미터 탐색)으로 다시 학습했더니 **구형 `ComplEx`·`DistMult`·`RESCAL`이 신형 `RotatE`와 거의 동급(MRR `0.34~0.35`)**까지 올라왔다.
   - 즉 실전에서는 **스코어 함수 수식 차이보다 손실함수·음성 샘플링·정규화 세팅이 성능을 훨씬 크게 좌우**한다.

---

## 2. 연산 속도 · 메모리 · 확장성 성능 비교

| 계열 | 파라미터 규모 (노드 $N$, 관계 $R$, 차원 $d$) | 신규 노드(Inductive) | 실무 병목 |
|---|---|---|---|
| **TransE / DistMult** | $(N + R)d$ (최소, 매우 빠름) | ❌ (재학습 필요) | 대칭 또는 비대칭 표현 한계 |
| **ComplEx / RotatE** | $2(N + R)d$ (복소수라 **메모리 2배**) | ❌ (재학습 필요) | 새 개체가 매일 추가되는 서비스엔 불리 |
| **GCN** | 층당 $d^2$ (단, 전체 인접행렬 필요) | ❌ (Transductive) | 노드 수백만 개 이상이면 메모리 한계 |
| **GraphSAGE** | 층당 $2d^2$ (**이웃 샘플링으로 빠름**) | ✅ (**실시간 추론**) | 샘플링 분산 |
| **GAT** | 층당 $d^2 + 2d$ (모든 엣지 어텐션 연산) | ✅ | 허브 노드(Degree 큼) 많으면 연산 급증 |
| **R-GCN** | 층당 $(R + 1)d^2$ (**가장 무거움**) | ✅ | 관계가 수백 개면 기저 분해(Basis) 필수 |

### 트리플 규모별 체감 연산 비용 (단일 GPU: RTX 4090 / A100, $d=256$ 기준)

KG ML 비용은 **“메모리(VRAM)는 엔티티 수($N$) × 차원($d$), 학습 시간은 트리플 수($T$) × 음성 샘플 수($k$)”**로 결정된다.

- **KGE 학습 VRAM 공식 (`float32` + Adam 상태 ≈ 파라미터당 16 byte):**
  - 실수 모델(`TransE`/`DistMult`): $16 \times (N + R) \times d$ 바이트
  - 복소수 모델(`ComplEx`/`RotatE`): 실수부+허수부 2배 → $32 \times (N + R) \times d$ 바이트 *(예: $N=100$만, $d=256$이면 임베딩+Adam만 약 8.2 GB; $N=1,000$만이면 약 82 GB로 단일 GPU 불가)*
- **KGE 학습 시간 공식:** 정답 트리플 1개당 가짜 음성 샘플 $k = 64 \sim 256$개를 함께 채점하므로 1에폭 연산량은 $O(T \times k \times d)$에 비례한다.

| 트리플 규모 ($T$) | 대략 엔티티 ($N$) | KGE (ComplEx / RotatE) | GNN (R-GCN / GraphSAGE) | 온톨로지(Oxigraph) + LightGBM |
|---|---|---|---|---|
| **~10만 트리플** *(사내 중소 KG, FB15k-237급 27만)* | ~1~3만 | VRAM **< 1 GB** · 학습 **2~15분** *(노트북 가능)* | Full-batch 가능 · 학습 **5~20분** | **CPU 수 초** *(GPU 불필요)* |
| **~100만 트리플** *(중견 도메인 KG)* | ~10~30만 | VRAM **2~4 GB** · 학습 **30분~2시간** | Full-batch R-GCN **OOM 주의** → **GraphSAGE 미니배치 필수** (1~3시간) | **CPU 1분 내외** · RAM 4~8 GB |
| **~1,000만 트리플** *(대규모 기업 KG)* | ~100~300만 | VRAM **10~25 GB** · 학습 **반나절~1일** | **GraphSAGE 샘플링 전용** *(이웃 폭발 방지: 2-hop 제한)* | **CPU 수 분** · RAM 16~32 GB |
| **1억 트리플+** *(Wikidata·Freebase급)* | ~1,000만+ | **단일 GPU 불가 (80GB+)** → **DGL-KE / PyTorch-BigGraph 분산** | 분산 그래프 저장소 + 멀티 GPU 필수 *(인프라 비용 급증)* | 트리플스토어 분산 + GBDT *(가장 현실적)* |

> **실무 병목 포인트:**
> - **GNN 이웃 폭발**(Neighbor Explosion): 평균 차수가 20인 그래프에서 3-hop GNN을 돌리면 노드 1개 추론에 $20^3 = 8,000$개 이웃을 불러와야 한다. 그래서 실전 GNN은 보통 **2-hop + 이웃 샘플링(GraphSAGE)**으로 제한한다.
> - **가성비 기준선:** 정형 피처(매출·이력 등)가 함께 있는 기업 문제라면 **1,000만 트리플까지도 CPU만으로 수 분 만에 끝나는 `온톨로지 추론 + LightGBM`**이 압도적으로 경제적이다.

---

## 3. 특성별 알고리즘 정밀 비교 (어떤 상황에서 누가 강한가?)

### ① KGE 4종: 관계 패턴 · 연산 특성별 비교

| 그래프·관계 특성 | TransE | DistMult | ComplEx | RotatE | 실무 예시 |
|---|---|---|---|---|---|
| **대칭 관계** (`A↔B`) | ❌ 약함 | ✅ 강함 | ✅ 강함 | ✅ 강함 | 경쟁사, 협업, 친구 관계 |
| **비대칭·방향 관계** (`A→B`) | ✅ 강함 | ❌ 불가 | ✅ 강함 | ✅ 강함 | 모회사→자회사, 상위→하위 분류 |
| **역관계** (`A→B` ↔ `B→A`) | ✅ 강함 | ❌ 불가 | ✅ 강함 | ✅ 강함 | 고용한다 ↔ 소속된다 |
| **합성·전이 관계** (`A→B→C`) | ✅ 강함 | ❌ 약함 | ⚠️ 약함 | ✅ 강함 | 소유 체인, 부품·정책 의존 체인 |
| **1:N / N:1 다중 매핑** | ❌ 약함 | ✅ 양호 | ✅ 양호 | ✅ 양호 | 1개 기업이 제품 50개 보유 |
| **속도·메모리 가성비** | ✅ 빠름 (`1x`) | 🏆 최고 (`0.76x`) | ⚠️ 보통 (`1.68x`, 메모리 2배) | ⚠️ 느림 (`2.33x`, 메모리 2배) | `run_case.py` 실측 기준 |

### ② GNN 4종 vs 그래프피처+LightGBM: 구조·운영 특성별 비교

| 운영·데이터 특성 | GCN | GraphSAGE | GAT | R-GCN | 그래프피처 + LightGBM |
|---|---|---|---|---|---|
| **신규 노드 실시간 추론 (Inductive)** | ❌ 불가 | 🏆 최강 | ✅ 가능 | ✅ 가능 | 🏆 최강 |
| **초대규모 그래프 (노드 수백만+)** | ❌ 메모리 한계 | 🏆 최강 (샘플링) | ⚠️ 연산 급증 | ❌ 무거움 | 🏆 최강 |
| **허브 노드·중요 이웃 선별** | ❌ 평균 희석 | ⚠️ 보통 | 🏆 최강 (어텐션 $\alpha_{vu}$) | ⚠️ 보통 | ✅ 집계 피처로 보완 |
| **다중 관계 온톨로지 (RDF 트리플)** | ❌ 엣지 단일화 | ❌ 엣지 단일화 | ❌ 엣지 단일화 | 🏆 전용 ($W_r$) | 🏆 OWL 추론 피처 결합 |
| **정형 피처(매출·이력) 비중 큼** | ⚠️ 약함 | ⚠️ 보통 | ⚠️ 보통 | ⚠️ 보통 | 🏆 압승 (`NaN`·SHAP) |
| **해석 가능성 & 빠른 프로덕션 배포** | ⚠️ 낮음 | ⚠️ 낮음 | ✅ 어텐션 시각화 | ⚠️ 낮음 | 🏆 최고 (SHAP·단조제약) |

---

## 4. 실무 선택 의사결정 흐름

```mermaid
flowchart TB
    classDef q fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef a fill:#ecfdf5,stroke:#059669,color:#065f46

    Start["관계형 데이터 / 지식그래프 ML 문제"]:::q --> Q1{"정형 피처(매출·이력)가<br>주 신호인가?"}:::q
    Q1 -->|"예 (대부분 기업 문제)"| A1["그래프 피처(중심성·이웃집계·OWL추론)<br>+ LightGBM / XGBoost (속도·성능 1순위)"]:::a
    Q1 -->|"아니오 (순수 링크·구조 예측)"| Q2{"신규 노드가 실시간으로<br>계속 들어오는가?"}:::q
    Q2 -->|"예 (사기 탐지·추천)"| A2["GraphSAGE (또는 GAT)<br>Inductive 실시간 추론"]:::a
    Q2 -->|"아니오 (정적 KG 결측 보완)"| A3["ComplEx 또는 RotatE<br>(음성샘플링·정규화 튜닝)<br>-> Top-K 후보 + SHACL/HITL"]:::a
```

---

## 5. 실행 및 원문 레퍼런스

```bash
python3 notes/03-cases/04-kg_ml_benchmark/run_case.py
```

*(노드 10만 개 · 관계 200개 · 차원 256 기준 모델별 파라미터·메모리 규모와 스코어 함수 연산 속도 실측)*

- **RotatE 및 FB15k-237 벤치마크 원문 (ICLR 2019):** Sun et al., *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space* — [arXiv:1902.10197](https://arxiv.org/abs/1902.10197)
- **“구형 모델도 학습법이 중요” 벤치마크 원문 (ICLR 2020):** Ruffinelli et al., *You CAN Teach an Old Dog New Tricks! On Training Knowledge Graph Embeddings* — [arXiv:1911.07893](https://arxiv.org/abs/1911.07893)
- **ComplEx 원문 (ICML 2016):** Trouillon et al., *Complex Embeddings for Simple Link Prediction* — [arXiv:1606.06357](https://arxiv.org/abs/1606.06357)
- **GraphSAGE 원문 (NeurIPS 2017):** Hamilton et al., *Inductive Representation Learning on Large Graphs* — [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- **R-GCN 원문 (ESWC 2018):** Schlichtkrull et al., *Modeling Relational Data with Graph Convolutional Networks* — [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
