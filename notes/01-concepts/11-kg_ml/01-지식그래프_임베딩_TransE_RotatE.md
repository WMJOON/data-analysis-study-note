---
title: 01. 지식그래프 임베딩 (KGE) — TransE · RotatE와 링크 예측
track: Track 11 (지식그래프 ML)
order: 1
parent: "../../../docs/01-학습_로드맵.md"
next: "[02-그래프 신경망(GNN) 직관: GCN · GraphSAGE · GAT](02-그래프_신경망_GNN_직관.md)"
estimated_time: 20분
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 지식그래프, KGE, TransE, RotatE, 링크예측, 온톨로지]
---

# 01. 지식그래프 임베딩 (KGE) — TransE · RotatE와 링크 예측

> **트랙:** Track 11. 지식그래프 ML · **소요 시간:** 약 20분 · **다음:** [02-그래프 신경망(GNN) 직관: GCN · GraphSAGE · GAT](02-그래프_신경망_GNN_직관.md) · **연결 사례:** [사례 04. KGE · GNN 실제 성능과 실무 선택](../../03-cases/04-kg_ml_benchmark/README.md) · **비교표:** [8. 지식그래프 ML (KGE · GNN)](../../../docs/03-알고리즘_특성별_비교표.md#8-지식그래프-ml-kge--gnn--상세-벤치마크는-사례-04) / [12. 모델 해석 · 세계관 대조 (빈도주의 vs 베이즈 · OWL vs KGE)](../../../docs/03-알고리즘_특성별_비교표.md#12-모델-해석--세계관-대조-빈도주의-vs-베이즈--owl-vs-kge)

---

## 1.1 문제에서 출발하기: OWL 추론이 못 채우는 빈칸

온톨로지(OWL) 추론기는 **공리가 명시된 관계**만 100% 확실하게 연역(Deduction)한다.
하지만 실제 지식그래프(기업·제품·인물·논문 그래프)는 대부분 불완전하다.

- 예: `(회사A, :경쟁한다, 회사B)`, `(회사A, :주력시장, SaaS)`, `(회사C, :주력시장, SaaS)`는 알지만, `회사C`가 `회사B`와 경쟁하는지는 공리로 연역할 수 없다.
- **지식그래프 임베딩**(KGE, Knowledge Graph Embedding)은 모든 개체(노드)와 관계(엣지)를 저차원 벡터 공간에 올린 뒤, “**아직 기록되지 않았지만 있을 법한 트리플 $(h, r, t)$의 확률**”을 예측(**링크 예측, Link Prediction**)한다.

| 구분 | OWL 추론 (연역, Symbolic) | 지식그래프 임베딩 KGE (귀납, Statistical) |
|---|---|---|
| **출발점** | 명시적 공리(대칭·전이·계층) | 그래프 전체의 통계적 연결 패턴 |
| **결론 성격** | **100% 참/거짓** (논리적 함의) | **순위·확률 점수** (후보 추천) |
| **강점** | 설명 가능, 정책·법규 검증에 완벽 | 공리로 쓰기 어려운 미묘한 유사성·결측 관계 발굴 |
| **결합 방식** | KGE가 후보 트리플 추천 → **SHACL/OWL 검증 + 사람 승인** 후 정본 편입 | — |

---

## 1.2 대표 KGE 모델 4종: 실수($\mathbb{R}^d$) vs 복소수($\mathbb{C}^d$)

각 모델은 주어진 트리플 `(주어 h, 관계 r, 목적어 t)`가 얼마나 그럴듯한지 **스코어 함수 $f(h, r, t)$**로 정의한다.
지식그래프 임베딩 전체가 복소임베딩인 것은 아니며, **기본 모델(TransE·DistMult)은 실수 벡터**($\mathbb{R}^d$)를 쓰고, **비대칭·역관계·합성까지 표현하려는 모델(ComplEx·RotatE)이 복소수 벡터**($\mathbb{C}^d$)를 도입한다.

### ① TransE (실수 $\mathbb{R}^d$) — 가장 직관적인 평행이동
관계 $\mathbf{r}$을 주어 $\mathbf{h}$에서 목적어 $\mathbf{t}$로 이동하는 **평행 이동 벡터**로 본다:

$$
\mathbf{h} + \mathbf{r} \approx \mathbf{t}, \qquad f_{\text{TransE}}(h, r, t) = - \Vert \mathbf{h} + \mathbf{r} - \mathbf{t} \Vert_p
$$

- **한계:** `1:N` 관계(예: 한 회사가 여러 제품을 가짐)나 **대칭 관계**(A와 B가 서로 경쟁 → $\mathbf{r} = \mathbf{0}$이 되어버림)를 표현하기 어렵다.

### ② DistMult (실수 $\mathbb{R}^d$) — 대칭 관계에 강함
세 실수 벡터의 원소별 곱 합(쌍선형 내적)을 쓴다:

$$
f_{\text{DistMult}}(h, r, t) = \langle \mathbf{h}, \mathbf{r}, \mathbf{t} \rangle = \sum_{k=1}^{d} h_k r_k t_k
$$

- **한계:** $h$와 $t$를 바꿔도 곱셈 결과가 똑같아 **비대칭(방향) 관계**(예: `모회사 → 자회사`)를 구분하지 못한다.

### ③ ComplEx (복소수 $\mathbb{C}^d$) — 켤레 복소수로 DistMult의 비대칭 한계 해결
DistMult를 **복소수 공간**($\mathbb{C}^d$)으로 확장하고, 목적어 벡터에 **켤레 복소수**($\bar{\mathbf{t}}$)를 취한 내적의 실수부($\text{Re}$)를 점수로 쓴다:

$$
f_{\text{ComplEx}}(h, r, t) = \mathrm{Re}\left(\langle \mathbf{h}, \mathbf{r}, \bar{\mathbf{t}} \rangle\right) = \mathrm{Re}\left(\sum_{k=1}^{d} h_k r_k \bar{t}_k\right)
$$

- **핵심 원리:** 켤레 복소수 $\bar{\mathbf{t}}$는 허수부 부호를 뒤집는다. 따라서 $h$와 $t$의 자리를 바꾸면 허수부 부호가 달라져, **대칭 관계와 비대칭(방향) 관계를 동시에 깔끔하게 표현**한다. *(단, 전이/합성 관계 표현은 RotatE보다 약하다.)*

### ④ RotatE (복소수 $\mathbb{C}^d$) — 복소 평면 회전으로 4대 관계 모두 표현
관계 $\mathbf{r}$을 복소수 평면에서의 **회전**(Rotation)으로 모델링한다:

$$
f_{\text{RotatE}}(h, r, t) = - \Vert \mathbf{h} \circ \mathbf{r} - \mathbf{t} \Vert \qquad (\text{단, } \lvert r_k \rvert = 1)
$$

- 180도 회전($r_k = -1$)이면 두 번 돌릴 때 제자리 → **대칭 관계** 완벽 표현!
- 각도 $\theta$ 회전 후 $-\theta$ 회전 → **역관계**, $\theta_1 + \theta_2$ → **전이/합성 관계**까지 모두 표현한다.

### 4종 한눈에 비교

| 모델 | 벡터 공간 | 관계 연산 | 대칭 | 비대칭 | 역관계 | 합성(전이) |
|---|---|---|---|---|---|---|
| **TransE** | 실수 ($\mathbb{R}^d$) | 평행이동 ($\mathbf{h}+\mathbf{r}$) | ❌ | ✅ | ✅ | ✅ |
| **DistMult** | 실수 ($\mathbb{R}^d$) | 실수 내적 | ✅ | ❌ | ❌ | ❌ |
| **ComplEx** | **복소수 ($\mathbb{C}^d$)** | 켤레 복소 내적 | ✅ | ✅ | ✅ | ❌ |
| **RotatE** | **복소수 ($\mathbb{C}^d$)** | 복소 평면 회전 | ✅ | ✅ | ✅ | ✅ |

*(구현 시 $d$차원 복소 임베딩은 실수부 $d$개 + 허수부 $d$개 = 총 $2d$개 실수로 저장한다. 한편 RAG용 텍스트 임베딩 모델은 모두 일반 실수 벡터 $\mathbb{R}^d$다.)*

---

## 1.3 학습 방식(Negative Sampling)과 평가 지표(Hits@K · MRR)

지식그래프에는 **참인 트리플만 있고 거짓 트리플이 없다(OWA!).**
그래서 학습할 때는 참인 트리플 $(h, r, t)$의 머리나 꼬리를 무작위로 바꾼 **가짜 트리플** $(h', r, t)$ 또는 $(h, r, t')$ (**음성 샘플링**, Negative Sampling)을 만들어, 참 트리플 점수가 거짓보다 최소 마진 $\gamma$만큼 높도록 학습한다:

$$
\mathcal{L} = \sum_{(h,r,t)\in \mathcal{G}} \sum_{(h^{\prime},r,t^{\prime})\in \mathcal{G}^{\prime}} \max\left(0, \gamma - f(h, r, t) + f(h^{\prime}, r, t^{\prime})\right)
$$

- **평가 지표:** 가려둔 정답 목적어 $t$를 전체 후보 중에서 몇 등으로 맞췄는지 **MRR**과 **Hits@1 / Hits@3 / Hits@10** *(상위 $K$개 안에 정답이 들어온 비율 — Track 10-01 참고)*로 측정한다.

```mermaid
flowchart LR
    classDef g fill:#eff6ff,stroke:#2563eb,color:#1e3a8a
    classDef m fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef v fill:#ecfdf5,stroke:#059669,color:#065f46

    KG["불완전한 지식그래프 (참 트리플만 존재)"]:::g --> Neg["Negative Sampling: 거짓 후보 생성"]:::m
    Neg --> KGE["KGE 학습 (RotatE 등): 참 점수↑ · 거짓 점수↓"]:::m
    KGE --> Cand["빠진 링크 후보 Top-K 추천"]:::g
    Cand --> Gate["SHACL/OWL 모순 검사 + 사람(HITL) 승인"]:::v
```

---

## 1.4 [3축 지식 정리]

- **원리 (What):** KGE는 트리플 $(h, r, t)$를 벡터 연산(평행이동·회전)으로 모델링해, 공리로 연역되지 않는 **결측 관계**(Link Prediction)를 확률·순위로 추정한다.
- **보는 법 (How):** 대칭·방향·합성 관계가 섞인 온톨로지에는 TransE보다 **RotatE / ComplEx**가 적합하며, 평가에는 **Filtered MRR · Hits@K**를 본다.
- **함정과 경계 (When / Limit):** KGE가 예측한 링크는 통계적 후보일 뿐 논리적 진리가 아니다. 정본 온톨로지에 넣기 전에 반드시 **SHACL/OWL 일관성 검사와 근거 확인**을 거쳐야 한다.
