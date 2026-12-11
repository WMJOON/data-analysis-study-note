# 09. 컴퓨터비전 (Computer Vision) 실습 예제 (`09-computer_vision/`)

> **상위 목차:** [02-examples/README.md](../README.md) · [도메인·태스크별 평가지표 지도](../../../docs/03-알고리즘_특성별_비교표.md#13-도메인--태스크별-평가지표-및-에러-진단-지도-cv--문서-ai--nlp)
>
> 컴퓨터비전 태스크별 오류 분해·불균형 교정·평가 실습 모음입니다.

## 수록 태스크 예제

| 번호 | 태스크 예제 (바로 읽기) | 실행 코드 | 다루는 내용 |
|---|---|---|---|
| 1 | [01. 이미지 6클래스 계층 오류 분해 · 사후 로짓 보정](01-hierarchy_logit_adjustment.md) | [`01_hierarchy_logit_adjustment.py`](01_hierarchy_logit_adjustment.py) | 동물·탈것 Superclass Fine/Coarse 오류 분해, 재학습 없는 사후 로짓 보정 |
| 2 | [02. 객체 탐지 IoU · TIDE 6종 오류 분해](02-object_detection_tide.md) | [`02_object_detection_tide.py`](02_object_detection_tide.py) | 제조 불량 탐지 Precision/Recall@0.5를 Cls·Loc·Dup·Bkg·Miss로 정량 분해 |
