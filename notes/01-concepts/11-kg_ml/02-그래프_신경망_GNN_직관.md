---
title: 02. 그래프 신경망(GNN) 직관 — GCN · GraphSAGE · GAT
track: Track 11 (지식그래프 ML)
order: 2
parent: "../../../docs/01-학습_로드맵.md"
prev: "[01-지식그래프 임베딩(KGE): TransE · RotatE](01-지식그래프_임베딩_TransE_RotatE.md)"
next: "[03-온톨로지 × ML 하이브리드 파이프라인](03-온톨로지_ML_하이브리드_파이프라인.md)"
estimated_time: 20분
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, GNN, 그래프신경망, GCN, GraphSAGE, GAT, MessagePassing]
---

# 02. 그래프 신경망(GNN) 직관 — GCN · GraphSAGE · GAT

> **트랙:** Track 11. 지식그래프 ML · **소요 시간:** 약 20분 · **이전:** [01-지식그래프 임베딩(KGE): TransE · RotatE](01-지식그래프_임베딩_TransE_RotatE.md) · **다음:** [03-온톨로지 × ML 하이브리드 파이프라인](03-온톨로지_ML_하이브리드_파이프라인.md) · **연결 사례:** [사례 04. KGE · GNN 실제 성능과 실무 선택](../../03-cases/04-kg_ml_benchmark/README.md) · **비교표:** [8. 지식그래프 ML (KGE · GNN)](../../../docs/03-알고리즘_특성별_비교표.md#8-지식그래프-ml-kge--gnn--상세-벤치마크는-사례-04)

---

## 2.1 핵심 직관: “내 이웃의 정보를 모아 나를 업데이트한다” (Message Passing)

일반 머신러닝(LightGBM)은 각 행(노드)의 자기 속성만 본다.
반면 **그래프 신경망**(GNN, Graph Neural Network)은 **노드의 자기 속성(피처)과 이웃 연결 구조를 동시에 학습**한다.

핵심 메커니즘은 단 한 문장이다:
> **1층(1-Hop)을 거칠 때마다, 모든 노드가 자기 이웃들의 벡터를 모아(Aggregate) 자기 벡터와 합쳐(Update) 새 표현을 만든다.**

$$
h_v^{(l+1)} = \sigma\left(W^{(l)} \cdot \text{AGG}\left(\left\lbrace h_u^{(l)} : u \in \mathcal{N}(v) \cup \lbrace v\rbrace \right\rbrace \right)\right)
$$

- **$h_v^{(l)}$:** $l$번째 층에서 노드 $v$의 벡터 표현 ($l=0$일 때는 원본 피처).
- **$\mathcal{N}(v)$:** 노드 $v$와 직접 연결된 1-홉 이웃 노드 집합.
- **$\text{AGG}$:** 이웃 벡터들을 하나로 합치는 함수(평균·합·어텐션 가중합).
- **$W^{(l)}$:** 학습되는 가중치 행렬, **$\sigma$:** 비선형 활성화 함수(ReLU 등).
- **층 수 $L$의 의미:** 2층 GNN이면 **2-홉**(친구의 친구)까지의 구조와 속성 정보를 모아 판단한다.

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

## 2.2 대표 GNN 4대장 비교 및 개별 수식: GCN · GraphSAGE · GAT · R-GCN

| 모델 | 이웃 집계 방식 ($\text{AGG}$) | 강점 | 한계 / 주의점 |
|---|---|---|---|
| **GCN** *(Kipf & Welling, 2017)* | 이웃 차수(Degree)로 대칭 정규화한 **고정 가중 평균** | 구조가 간결하고 이론의 기준점 | 전체 인접행렬 필요 → 신규 노드 실시간 추론(Inductive) 약함 |
| **GraphSAGE** *(Hamilton et al., 2017)* | 이웃을 **고정 개수만 샘플링** 후 자기 벡터와 이어붙임(`CONCAT`) | **초대규모 그래프 + 신규 노드 추론(Inductive)** 실무 최강 | 이웃 샘플링 분산 존재 |
| **GAT** *(Veličković et al., 2018)* | 이웃마다 **어텐션 가중치 $\alpha_{vu}$**를 동적으로 학습해 가중합 | 중요한 이웃(예: 사기 의심 이웃)을 자동 선별 | GCN·GraphSAGE보다 연산량 큼 |
| **R-GCN** *(Schlichtkrull et al., 2018)* | **관계 유형 $r$마다 별도 가중치 행렬 $W_r$** 적용 | **온톨로지·지식그래프**(다중 관계 RDF)에 직접 적용 가능 | 관계 수가 수백 개면 파라미터 급증 → 기저 분해(Basis) 필요 |

### ① GCN (Graph Convolutional Network) — [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
$$
h_v^{(l+1)} = \sigma\left(\sum_{u \in \mathcal{N}(v) \cup \lbrace v\rbrace } \frac{1}{\sqrt{\tilde{d}_v \tilde{d}_u}} W^{(l)} h_u^{(l)}\right)
$$

- **$\tilde{d}_v = |\mathcal{N}(v)| + 1$:** 자기 자신(Self-loop)을 포함한 노드 $v$의 차수. 연결이 아주 많은 허브 노드의 영향이 폭발하지 않도록 $\sqrt{\tilde{d}_v \tilde{d}_u}$로 나눠 정규화한다.

### ② GraphSAGE (Sample and Aggregate) — [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
$$
h_{\mathcal{N}(v)}^{(l+1)} = \text{AGG}\left(\left\lbrace h_u^{(l)} : u \in \mathcal{N}_S(v)\right\rbrace \right)
$$

$$
h_v^{(l+1)} = \sigma\left(W^{(l)} \cdot \text{CONCAT}\left(h_v^{(l)}, h_{\mathcal{N}(v)}^{(l+1)}\right)\right)
$$

- **$\mathcal{N}_S(v)$:** 전체 이웃 대신 **고정 개수(예: 10~25개)만 무작위 샘플링**한 이웃 집합.
- **$\text{CONCAT}$:** 이웃 요약 벡터와 **자기 자신 벡터 $h_v^{(l)}$를 섞지 않고 나란히 이어붙여** 자기 고유 특성을 보존한다.

### ③ GAT (Graph Attention Network) — [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)
$$
e_{vu} = \text{LeakyReLU}\left(\mathbf{a}^{\top}\left[W h_v^{(l)} \Vert W h_u^{(l)}\right]\right), \qquad \alpha_{vu} = \frac{\exp(e_{vu})}{\sum_{k \in \mathcal{N}(v)\cup\lbrace v\rbrace } \exp(e_{vk})}
$$

$$
h_v^{(l+1)} = \sigma\left(\sum_{u \in \mathcal{N}(v) \cup \lbrace v\rbrace } \alpha_{vu} W h_u^{(l)}\right)
$$

- **$e_{vu}$:** 노드 $v$와 이웃 $u$의 벡터를 이어붙여($\Vert$) 학습 가능한 어텐션 벡터 $\mathbf{a}$와 내적한 원시 중요도 점수.
- **$\alpha_{vu}$:** Softmax로 합이 1이 되게 정규화한 가중치. 중요한 이웃일수록 $\alpha_{vu}$가 커지고 무관한 이웃은 0에 가까워진다.

### ④ R-GCN (Relational GCN — 지식그래프·온톨로지 전용) — [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
$$
h_v^{(l+1)} = \sigma\left(W_0^{(l)} h_v^{(l)} + \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{N}_r(v)} \frac{1}{c_{v,r}} W_r^{(l)} h_u^{(l)}\right)
$$

- **$\mathcal{R}$:** 그래프의 모든 관계 유형 집합(예: `:ownedBy`, `:competesWith`, `:sells`).
- **$\mathcal{N}_r(v)$:** 관계 $r$로 연결된 이웃 집합 · **$W_r^{(l)}$:** 관계 $r$ 전용 가중치 행렬 · **$W_0^{(l)}$:** 자기 자신 가중치 · **$c_{v,r}$:** 보통 $|\mathcal{N}_r(v)|$로 정규화.
- **핵심:** 일반 GCN은 모든 엣지를 똑같이 취급하지만, R-GCN은 **“모회사 관계”와 “경쟁 관계”에 서로 다른 변환 행렬 $W_r$을 적용**해 RDF 지식그래프를 그대로 학습할 수 있다.

---

## 2.3 GNN의 대표 함정: 과평활화 (Over-smoothing)

딥러닝은 층을 50층·100층 깊게 쌓으면 좋아진다고 생각하기 쉽지만, **GNN은 보통 2~3층만 쌓는다.**
- 5층·10층 이상 깊게 쌓으면 모든 노드가 그래프 전체의 이웃을 계속 평균내게 되어, **서로 다른 노드들의 벡터가 전부 똑같은 평균값으로 뭉개지는 과평활화**(Over-smoothing)가 발생한다.

---

## 2.4 실무 선택: “그래프 데이터면 무조건 GNN을 써야 하나?”

**아니다.** 실무에서는 아래 순서로 올라가는 것이 훨씬 빠르고 안전하다.

1. **1단계 (대부분 여기서 해결):** 그래프에서 **중심성(Degree·PageRank) + 이웃 집계 피처(이웃 중 사기 비율) + 커뮤니티 ID**를 뽑아 테이블에 붙인 뒤 **LightGBM / XGBoost**로 학습.
2. **2단계 (GNN 도입 시점):** 2~3홉 이상의 복잡한 다중 관계 패턴(이종 그래프: 사용자–기기–IP–계정)이 핵심 신호이고, 수동 그래프 피처만으로는 한계가 뚜렷할 때 **GraphSAGE / GAT / R-GCN**(관계 유형별 가중치)을 도입한다.

---

## 2.5 [3축 지식 정리]

- **원리 (What):** GNN은 **Message Passing**(이웃 집계 → 자기 업데이트)을 2~3층 반복해 노드 속성과 연결 구조를 하나의 임베딩으로 학습한다.
- **보는 법 (How):** 대규모·신규 노드 대응엔 **GraphSAGE**, 이웃별 중요도 차별화엔 **GAT**, 관계 종류가 여러 개인 온톨로지·지식그래프엔 **R-GCN**을 검토한다.
- **함정과 경계 (When / Limit):** 층을 깊게 쌓으면 **과평활화**로 성능이 무너지고, 정형 피처가 강할 때는 **그래프 피처 + LightGBM**이 GNN보다 빠르고 성능도 잘 나오는 경우가 많다.
