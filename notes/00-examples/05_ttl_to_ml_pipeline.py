"""
05. 온톨로지(트리플 그래프) -> 전이 추론 & OWA(None) 피처화 -> 확률 예측 -> 정책 가드레일 실습
- 외부 패키지 없이 Python 표준 라이브러리만으로 엔드투엔드 하이브리드 흐름을 체험
  (실무에서는 트리플 저장소를 rdflib/pyoxigraph로, 확률 모델을 LightGBM/XGBoost로 교체)
"""
import math

# 1. 간이 지식그래프 (TTL 트리플 표현: (주어, 관계, 목적어))
TRIPLES = [
    # 소유 관계 (전이 공리: ownedBy+ 로 최상위 모회사 추론)
    ("CorpA", "ownedBy", "HoldCoX"),
    ("CorpB", "ownedBy", "CorpA"),
    ("HoldCoX", "status", "Sanctioned"),  # 제재 모회사!
    ("CorpC", "ownedBy", "HoldCoY"),
    ("HoldCoY", "status", "Clean"),
    # 계층 분류 (subClassOf 롤업)
    ("CorpA", "industry", "B2B_SaaS"),
    ("CorpB", "industry", "B2B_SaaS"),
    ("CorpC", "industry", "Consumer_App"),
    ("B2B_SaaS", "subClassOf", "Software"),
    ("Consumer_App", "subClassOf", "Software"),
    # 정량 속성 (CorpB는 연매출 미확인 -> OWA: None으로 유지!)
    ("CorpA", "revenue_억", 120),
    ("CorpC", "revenue_억", 85),
    ("CorpA", "late_payments", 0),
    ("CorpB", "late_payments", 1),
    ("CorpC", "late_payments", 0),
]


def get_ancestors(node: str, rel: str) -> set[str]:
    """전이 공리(rel+) 추론: 모든 조상 노드 탐색"""
    visited, stack = set(), [node]
    while stack:
        cur = stack.pop()
        for s, p, o in TRIPLES:
            if s == cur and p == rel and o not in visited:
                visited.add(o)
                stack.append(o)
    return visited


def get_attr(node: str, rel: str):
    """SPARQL OPTIONAL에 해당: 값이 없으면 0이 아니라 None(OWA 미확인) 반환"""
    for s, p, o in TRIPLES:
        if s == node and p == rel:
            return o
    return None


def extract_features(corp: str) -> dict:
    """온톨로지 추론 + 계층 롤업 + OWA(None) 보존 피처 테이블 생성"""
    parents = get_ancestors(corp, "ownedBy")
    sanctioned_parent = any(get_attr(p, "status") == "Sanctioned" for p in parents)
    industry = get_attr(corp, "industry")
    top_sector = next(iter(get_ancestors(industry, "subClassOf")), None) if industry else None
    return {
        "corp": corp,
        "industry": industry,
        "top_sector": top_sector,
        "revenue_억": get_attr(corp, "revenue_억"),  # None 유지 (0 치환 금지!)
        "late_payments": get_attr(corp, "late_payments"),
        "sanctioned_parent": sanctioned_parent,
    }


def predict_approval_prob(feat: dict) -> float:
    """간이 확률 모델 (실무에서는 LightGBM/XGBoost — 결측 None은 별도 분기/패널티 처리)"""
    z = 1.5
    rev = feat["revenue_억"]
    z += 0.01 * rev if rev is not None else -0.4  # 미확인(OWA)에 대한 별도 처리
    z -= 0.9 * (feat["late_payments"] or 0)
    return 1.0 / (1.0 + math.exp(-z))


def policy_guardrail(feat: dict, prob: float) -> tuple[str, str]:
    """사후 정책 가드레일 (SHACL/OWL 규칙): 확률이 높아도 제재 모회사 계열이면 무조건 거절"""
    if feat["sanctioned_parent"]:
        return "REJECT (정책 차단)", "전이 추론: 제재 모회사(HoldCoX) 소속"
    if prob >= 0.70:
        return "APPROVE", f"ML 확률 통과 ({prob*100:.1f}%)"
    return "REVIEW (수동 심사)", f"ML 확률 경계 ({prob*100:.1f}%)"


if __name__ == "__main__":
    print("=== 온톨로지(전이추론·OWA) -> ML 확률 예측 -> 정책 가드레일 ===")
    for corp in ["CorpA", "CorpB", "CorpC"]:
        feat = extract_features(corp)
        prob = predict_approval_prob(feat)
        decision, reason = policy_guardrail(feat, prob)
        print(
            f"{corp} | 매출={str(feat['revenue_억']):<4} | 제재모회사={str(feat['sanctioned_parent']):<5} "
            f"| ML승인확률={prob*100:5.1f}% | 최종={decision} ({reason})"
        )
