---
title: CV 02. 객체 탐지(Object Detection) IoU · TIDE 6종 오류 분해 예제
category: 실행 결과 해설 예제
parent: "README.md"
status: active
updated: 2026-12-11
tags: [학습자료, 데이터분석, 컴퓨터비전, 객체탐지, IoU, mAP, TIDE, 오류분해]
---

# CV 02. 객체 탐지(Object Detection) IoU · TIDE 6종 오류 분해

> **상위 목차:** [02-examples/README.md](../README.md) · [09-computer_vision/README.md](README.md) · **실행 스크립트:** [`02_object_detection_tide.py`](02_object_detection_tide.py)
>
> **대응 비교표:** [13. 도메인·태스크별 평가지표 지도 (컴퓨터비전)](../../../docs/03-알고리즘_특성별_비교표.md#13-도메인--태스크별-평가지표-및-에러-진단-지도-cv--문서-ai--nlp)

---

## 설정: 제조 불량 탐지 (정답 10개 · 예측 10개 · IoU 임계값 `0.5`)

- 3개 불량 클래스(`scratch`, `dent`, `stain`) 총 10개 정답 박스(소형 불량 2개 포함)에 대해 모델이 10개 박스를 예측했다.
- 단순 총점은 **`Precision@0.5 = 50.0%`, `Recall@0.5 = 50.0%`**로 절반을 틀렸는데, **왜 틀렸는지** TIDE 기준으로 6종 분해했다.

---

## TIDE 6종 오류 분해 결과

| 오류 유형 | 건수 | 의미 | 실무 처방 |
|---|---|---|---|
| **TP (정답 매칭)** | `5건` | 클래스 일치 + `IoU >= 0.5` | 유지 |
| **Cls (분류 오류)** | **`2건`** | 위치는 맞췄으나 불량 종류 오분류 | 분류 헤드·라벨 경계 보강 |
| **Miss (순수 미탐)** | **`2건`** | **소형 불량(20×20) 아예 못 찾음** | 입력 해상도 상향 · 소형 앵커/FPN 보강 |
| **Loc (위치 어긋남)** | `1건` | 클래스는 맞으나 `0.1 <= IoU < 0.5` | BBox 회귀 손실(CIoU/GIoU) 보강 |
| **Dup (중복 박스)** | `1건` | 이미 맞춘 불량 위에 겹친 박스 추가 예측 | **NMS IoU 임계값** 튜닝 |
| **Bkg (배경 오탐)** | `1건` | 아무 불량도 없는 배경(`IoU < 0.1`)을 오탐 | Hard Negative 학습 · 신뢰도 임계값 상향 |
| **Both (Cls+Loc)** | `0건` | 위치·클래스 모두 불일치 | — |

```mermaid
xychart-beta
    title "객체 탐지 예측 10건 + 미탐 2건 TIDE 오류 분해 (건)"
    x-axis ["TP(성공)", "Cls(분류)", "Miss(소형미탐)", "Loc(위치)", "Dup(중복)", "Bkg(배경)"]
    y-axis "건수" 0 --> 6
    bar [5, 2, 2, 1, 1, 1]
```

- **핵심 교훈:** “mAP가 50%다”라는 숫자 하나만으로는 무엇을 고쳐야 할지 알 수 없다. **TIDE 오류 분해**를 하면 *“중복 박스(Dup)는 NMS만 고치면 되고, 진짜 큰 손실은 소형 불량 미탐(Miss)과 분류 오류(Cls)다”*라는 개선 우선순위가 바로 나온다.

---

### 직접 실행해보기
```bash
python3 notes/02-examples/09-computer_vision/02_object_detection_tide.py
```
