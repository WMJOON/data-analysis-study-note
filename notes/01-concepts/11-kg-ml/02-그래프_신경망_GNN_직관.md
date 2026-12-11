---
title: 02. 그래프 신경망(GNN) 직관 — GCN · GraphSAGE · GAT
track: Track 11 (지식그래프 ML)
order: 2
parent: "../../../docs/01-학습-로드맵.md"
prev: "[01-지식그래프 임베딩(KGE): TransE · RotatE](01-지식그래프_임베딩_TransE_RotatE.md)"
next: "[03-온톨로지 × ML 하이브리드 파이프라인](03-온톨로지_ML_하이브리드_파이프라인.md)"
estimated_time: 20분
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, GNN, 그래프신경망, GCN, GraphSAGE, GAT, MessagePassing]
---

# 02. 그래프 신경망(GNN) 직관 — GCN · GraphSAGE · GAT

> **트랙:** Track 11. 지식그래프 ML · **소요 시간:** 약 20분 · **이전:** [01-지식그래프 임베딩(KGE): TransE · RotatE](01-지식그래프_임베딩_TransE_RotatE.md) · **다음:** [03-온톨로지 × ML 하이브리드 파이프라인](03-온톨로지_ML_하이브리드_파이프라인.md)

---

## 2.1 핵심 직관: “내 이웃의 정보를 모아 나를 업데이트한다” (Message Passing)

일반 머신러닝(LightGBM)은 각 행(노드)의 자기 속성만 본다.
반면 **그래프 신경망(GNN, Graph Neural Network)**은 **노드의 자기 속성(피처)과 이웃 연결 구조를 동시에 학습**한다.

핵심 메커니즘은 단 한 문장이다:
> **1층(1-Hop)을 거칠 때마다, 모든 노드가 자기 이웃들의 벡터를 모아(Aggregate) 자기 벡터와 합쳐(Update) 새 표현을 만든다.**

$$h_v^{(l+1)} = \sigma\!\left(W^{(l)} \cdot \text{AGG}\!\left(\left\{h_u^{(l)} : u \in \mathcal{N}(v) \cup \{v\}\right\}\right)\right)$$

- **$h_v^{(l)}$:** $l$번째 층에서 노드 $v$의 벡터 표현 ($l=0$일 때는 원본 피처).
- **$\mathcal{N}(v)$:** 노드 $v$와 직접 연결된 1-홉 이웃 노드 집합.
- **$\text{AGG}$:** 이웃 벡터들을 하나로 합치는 함수(평균·합·어텐션 가중합).
- **$W^{(l)}$:** 학습되는 가중치 행렬, **$\sigma$:** 비선형 활성화 함수(ReLU 등).
- **층 수 $L$의 의미:** 2층 GNN이면 **2-홉(친구의 친구)**까지의 구조와 속성 정보를 모아 판단한다.

```mermaid
flowchart LR
    classDef n fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef t fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef o fill:#ecfdf5,stroke:#059669,color:#065f46

    N1["이웃 u1 (사기 이력)"]:::n --> Agg["Aggregate<br>(평균 / 어텐션 가중합)"]:::t
    N2["이웃 u2 (정상)"]:::n --> Agg
    Self["타깃 노드 v<br>(자기 속성)"]:::n --> Agg
    Agg --> Upd["선형변환 W + 활성화 σ<br>-> 갱신된 벡터 h_v"]:::o
    Upd --> Pred["노드 분류 / 링크 예측"]:::o
```

---

## 2.2 대표 GNN 3대장 비교: GCN · GraphSAGE · GAT

| 모델 | 이웃 집계 방식 ($\text{AGG}$) | 강점 | 한계 / 주의점 |
|---|---|---|---|
| **GCN** *(Graph Convolutional Network)* | 이웃 노드 수(Degree)로 정규화한 **단순 가중 평균** | 구조가 간결하고 이론의 기준점 | 전체 그래프 인접행렬이 필요해 **새 노드가 추가될 때(Inductive) 재학습 부담** |
| **GraphSAGE** *(Sample & Aggregate)* | 이웃을 **고정 개수만 샘플링**해 집계(Mean/Pool) | **초대규모 그래프 + 신규 노드 실시간 추론(Inductive)**에 실무 최강 | 샘플링 분산 존재 |
| **GAT** *(Graph Attention Network)* | 이웃마다 **중요도 가중치 $\alpha_{vu}$(어텐션)**를 학습해 가중합 | “사기 의심 이웃에 더 큰 가중치”처럼 **중요한 이웃을 자동 선별** | 계산량이 GCN·GraphSAGE보다 큼 |

### GAT 어텐션 가중합 수식
$$h_v^{(l+1)} = \sigma\!\left(\sum_{u \in \mathcal{N}(v) \cup \{v\}} \alpha_{vu}\, W h_u^{(l)}\right), \qquad \sum_{u} \alpha_{vu} = 1$$

*(이웃 $u$가 노드 $v$ 판단에 중요할수록 $\alpha_{vu}$가 커지고, 관련 없는 이웃은 0에 가까워진다.)*

---

## 2.3 GNN의 대표 함정: 과평활화 (Over-smoothing)

딥러닝은 층을 50층·100층 깊게 쌓으면 좋아진다고 생각하기 쉽지만, **GNN은 보통 2~3층만 쌓는다.**
- 5층·10층 이상 깊게 쌓으면 모든 노드가 그래프 전체의 이웃을 계속 평균내게 되어, **서로 다른 노드들의 벡터가 전부 똑같은 평균값으로 뭉개지는 과평활화(Over-smoothing)**가 발생한다.

---

## 2.4 실무 선택: “그래프 데이터면 무조건 GNN을 써야 하나?”

**아니다.** 실무에서는 아래 순서로 올라가는 것이 훨씬 빠르고 안전하다.

1. **1단계 (대부분 여기서 해결):** 그래프에서 **중심성(Degree·PageRank) + 이웃 집계 피처(이웃 중 사기 비율) + 커뮤니티 ID**를 뽑아 테이블에 붙인 뒤 **LightGBM / XGBoost**로 학습.
2. **2단계 (GNN 도입 시점):** 2~3홉 이상의 복잡한 다중 관계 패턴(이종 그래프: 사용자–기기–IP–계정)이 핵심 신호이고, 수동 그래프 피처만으로는 한계가 뚜렷할 때 **GraphSAGE / GAT / R-GCN(관계 유형별 가중치)**을 도입한다.

---

## 2.5 [3축 지식 정리]

- **원리 (What):** GNN은 **Message Passing(이웃 집계 → 자기 업데이트)**을 2~3층 반복해 노드 속성과 연결 구조를 하나의 임베딩으로 학습한다.
- **보는 법 (How):** 대규모·신규 노드 대응엔 **GraphSAGE**, 이웃별 중요도 차별화엔 **GAT**, 관계 종류가 여러 개인 온톨로지·지식그래프엔 **R-GCN**을 검토한다.
- **함정과 경계 (When / Limit):** 층을 깊게 쌓으면 **과평활화**로 성능이 무너지고, 정형 피처가 강할 때는 **그래프 피처 + LightGBM**이 GNN보다 빠르고 성능도 잘 나오는 경우가 많다.
