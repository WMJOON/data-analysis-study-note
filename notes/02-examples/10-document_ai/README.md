# 10. 문서 처리 · Document AI 실습 예제 (`10-document_ai/`)

> **상위 목차:** [02-examples/README.md](../README.md) · [도메인·태스크별 평가지표 지도](../../../docs/03-알고리즘_특성별_비교표.md#13-도메인--태스크별-평가지표-및-에러-진단-지도-cv--문서-ai--nlp)
>
> 문서 분류·OCR·표·정보추출(KIE) 파이프라인의 에러 슬라이싱 및 품질 진단 실습 모음입니다.

## 수록 태스크 예제

| 번호 | 태스크 예제 (바로 읽기) | 실행 코드 | 다루는 내용 |
|---|---|---|---|
| 1 | [01. OCR Error Slicing · Confident Learning 라벨 오류 탐지](01-ocr_slicing_confident_learning.md) | [`01_ocr_slicing_confident_learning.py`](01_ocr_slicing_confident_learning.py) | 재무 문서 4종 OCR 신뢰도 슬라이싱(정상 vs 저화질 스캔), Confident Learning 라벨 오류 탐지 |
| 2 | [02. OCR CER(S/D/I) · KIE(Exact vs ANLS) · SHACL 검증](02-ocr_cer_and_kie_pipeline.md) | [`02_ocr_cer_and_kie_pipeline.py`](02_ocr_cer_and_kie_pipeline.py) | 세금계산서 문자 오류율 분해, Exact vs ANLS 괴리, 산술·형식 사후 검수 게이트 |
