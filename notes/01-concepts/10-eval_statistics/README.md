# Track 12. LLM · 에이전트 평가(Evals)의 통계학 (`12-eval_statistics/`)

> [개념 노트 전체 목차](../README.md) · **이전:** [Track 11. 지식그래프 ML](../09-kg_ml/README.md)
>
> 동일 문항에서 두 모델/프롬프트의 차이를 통계적으로 검정(McNemar·Paired Bootstrap)하고, LLM 심판의 신뢰도(Cohen's Kappa·Krippendorff's Alpha)를 측정하는 트랙입니다.

## 수록 노트

| 번호 | 노트 | 다루는 핵심 내용 |
|---|---|---|
| 1 | [01. 모델 비교와 맥니마 검정 · 부트스트랩](01-모델_비교와_맥니마_검정_부트스트랩.md) | 대응표본 McNemar 정확 이항검정, Paired Bootstrap 95% CI |
| 2 | [02. LLM 심판과 평가자 일치도: Cohen's Kappa · Krippendorff's Alpha](02-LLM_심판과_평가자_일치도_카파.md) | 불균형 데이터 단순 일치율 함정, Cohen's Kappa, Krippendorff's Alpha |
| 3 | [03. 데이터셋 분포 검증과 평가셋 크기 설계](03-데이터셋_분포_검증과_평가셋_크기_설계.md) | 검정력 분석(MDE·최소 문항 수), KS-검정, PSI 드리프트, 적대적 검증(AUC) |

## 연결 실습 · 사례 · 비교표

- [실습 06 — 평가 통계 (McNemar·Bootstrap·Kappa)](../../02-examples/06-eval_mcnemar_kappa/README.md)
- [사례 03 — RAG · 에이전트 Eval 검증](../../03-cases/03-rag_eval/README.md)
