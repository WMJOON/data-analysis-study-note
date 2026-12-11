---
title: NLP 02. 비지도 토픽 군집화 — K-Means(강제 할당) vs DBSCAN(노이즈 분리)
category: 실행 결과 해설 예제
parent: "README.md"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, NLP, 비지도학습, 군집화, K-Means, DBSCAN, HDBSCAN]
---

# NLP 02. 비지도 토픽 군집화 — K-Means vs DBSCAN 노이즈 분리

> **상위 목차:** [02-examples/README.md](../README.md) · [08-natural_language_processing/README.md](README.md) · **실행 스크립트:** [`02_unsupervised_topic_clustering.py`](02_unsupervised_topic_clustering.py)
>
> **대응 노트:** [군집화와 비선형 시각화 (t-SNE · UMAP · HDBSCAN)](../../01-concepts/06-multivariate/04-군집화와_비선형_시각화_tSNE_UMAP.md)

---

## 설정: 라벨 없는 CS 문의 200건 (핵심 3개 토픽 + 잡음 20건)

- 핵심 불만 토픽 3개(`결제/환불`, `배송 지연`, `앱 크래시`, 각 60건)에 **어디에도 속하지 않는 단발성·잡음 문의 20건**(라벨 `-1`)을 섞었다.
- 정답 라벨 없이 **K-Means**(`K=3`)와 **밀도 기반 군집화**(`DBSCAN`)가 토픽과 노이즈를 얼마나 잘 가르는지 비교했다.

---

## 실행 결과 비교

| 알고리즘 | 탐지 군집 수 | 노이즈(`-1`) 분리 | 실제 노이즈 재현율 | **ARI (정답 일치도)** | **실루엣 점수** |
|---|---|---|---|---|---|
| **K-Means (`K=3`)** | `3` | **`0건`** *(잡음 20건 전부 강제 편입)* | `0%` | `0.845` | `0.718` |
| **DBSCAN (`eps=0.95`)** | `3` | **`21건`** | **`95%`** *(19/20 적중)* | **`0.971`** | **`0.801`** *(유효 군집)* |

```mermaid
xychart-beta
    title "K-Means(막대) vs DBSCAN(선): ARI와 실루엣 점수 비교"
    x-axis ["ARI (군집 정확도)", "Silhouette (군집 순도)"]
    y-axis "점수" 0.60 --> 1.00
    bar [0.845, 0.718]
    line [0.971, 0.801]
```

- **핵심 교훈:**
  1. K-Means는 모든 문서를 강제로 가장 가까운 군집에 밀어 넣기 때문에 잡음 문의가 핵심 토픽의 키워드 요약을 오염시킨다.
  2. 실무 NLP 토픽 모델링(`BERTopic` 등)에서 **UMAP + HDBSCAN/DBSCAN**을 쓰는 이유는, 분류할 수 없는 문서를 `-1(노이즈)`로 자동 격리해 **토픽 순도를 지키고 신규 이상 문의를 별도 큐로 뽑아낼 수 있기 때문**이다.

---

### 직접 실행해보기
```bash
python3 notes/02-examples/08-natural_language_processing/02_unsupervised_topic_clustering.py
```
