---
title: 10. 문서 분류(Document AI) — OCR Error Slicing과 Confident Learning 예제
category: 실행 결과 해설 예제
parent: "README.md"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 문서분류, DocumentAI, OCR, ErrorSlicing, ConfidentLearning, Cleanlab]
---

# 10. 문서 분류(Document AI) — OCR Error Slicing과 Confident Learning

> **상위 목차:** [02-examples/README.md](../README.md) · [10-document_ai/README.md](README.md) · **실행 스크립트:** [`01_ocr_slicing_confident_learning.py`](01_ocr_slicing_confident_learning.py)
>
> **대응 노트:** [로지스틱 회귀와 분류 평가지표 (2.5)](../../01-concepts/07-machine_learning/02-로지스틱_회귀와_분류_평가지표.md)

---

## 설정: 레이아웃 유사 재무 문서 4종 + OCR 노이즈 + 라벨 오류

- **대상 문서:** 표 레이아웃이 거의 비슷해 혼동이 잦은 재무 문서 4종(`견적서 · 발주서 · 거래명세서 · 세금계산서`) 400건
- **현실 노이즈 2가지:**
  1. 전체의 **25%는 저화질 스캔**(`OCR confidence < 0.85`)
  2. 전체의 **5%(20건)는 사람의 라벨링 오류**(Label Noise)

---

## 1. OCR 신뢰도 기준 Error Slicing (모델 문제 vs 앞단 OCR 문제 분리)

| 슬라이스 | 표본 수 | 정확도 | 해석 |
|---|---|---|---|
| 전체 데이터 | `400건` | `85.0%` | 표면적으로는 "분류 모델이 다소 애매함" |
| **정상 스캔 (`OCR >= 0.85`)** | `305건` | **`95.1%`** | **분류 모델 자체는 이미 매우 우수함** |
| **저화질 스캔 (`OCR < 0.85`)** | `95건` | **`52.6%`** *(−42.5%p!)* | **핵심 실패 슬라이스 — 모델 튜닝이 아니라 OCR 전처리·재스캔이 해법** |

```mermaid
xychart-beta
    title "문서 분류 OCR 품질 Error Slicing 정확도 비교 (%)"
    x-axis ["전체(n=400)", "정상 스캔(OCR>=0.85)", "저화질 스캔(OCR<0.85)"]
    y-axis "정확도 (%)" 0 --> 100
    bar [85.0, 95.1, 52.6]
```

---

## 2. Confident Learning 간이 라벨 오류 탐지 (확신 임계값 $\ge 0.75$)

| 항목 | 결과 | 해석 |
|---|---|---|
| 실제 주입된 라벨 오류 | `20건` | 데이터셋의 5%가 오라벨링 |
| 자동 탐지된 오류 후보 | **`15건`** | 주어진 라벨과 다른 클래스를 75% 이상 확신한 샘플 |
| **진짜 라벨 오류 적중** | **`15 / 15건`** | **정밀도 `100.0%` · 재현율 `75.0%`** (400건 전수 검수 대신 15건만 확인해 75% 정정!) |

- **실무 액션:**
  1. 문서 분류 성능이 안 나올 때 분류기 아키텍처를 바꾸기 전에 **OCR 신뢰도별 슬라이싱**으로 앞단 품질 문제부터 분리한다.
  2. 정상 스캔에서도 모델이 높은 확신으로 반기를 드는 샘플은 **Confident Learning**(`Cleanlab`)으로 추출해 라벨 검수 큐에 올린다.

---

### 직접 실행해보기
```bash
python3 notes/02-examples/10-document_ai/01_ocr_slicing_confident_learning.py
```
