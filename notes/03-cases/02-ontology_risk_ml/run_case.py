"""
사례 02 실행 스크립트: 지배구조 TTL -> 전이 추론 & OWA(None) 피처화 -> 확률 예측 -> 정책 가드레일
- 표준 라이브러리만 사용
"""
import math

TRIPLES = [
    ("CorpA", "ownedBy", "HoldCoX"),
    ("CorpB", "ownedBy", "CorpA"),
    ("HoldCoX", "status", "Sanctioned"),
    ("CorpC", "ownedBy", "HoldCoY"),
    ("HoldCoY", "status", "Clean"),
    ("CorpA", "industry", "B2B_SaaS"),
    ("CorpB", "industry", "B2B_SaaS"),
    ("CorpC", "industry", "Consumer_App"),
    ("B2B_SaaS", "subClassOf", "Software"),
    ("Consumer_App", "subClassOf", "Software"),
    ("CorpA", "revenue_억", 120),
    ("CorpC", "revenue_억", 85),
    ("CorpA", "late_payments", 0),
    ("CorpB", "late_payments", 1),
    ("CorpC", "late_payments", 0),
]


def ancestors(node: str, rel: str) -> set[str]:
    visited, stack = set(), [node]
    while stack:
        cur = stack.pop()
        for s, p, o in TRIPLES:
            if s == cur and p == rel and o not in visited:
                visited.add(o)
                stack.append(o)
    return visited


def attr(node: str, rel: str):
    for s, p, o in TRIPLES:
        if s == node and p == rel:
            return o
    return None


def run_pipeline(corp: str):
    parents = ancestors(corp, "ownedBy")
    sanctioned = any(attr(p, "status") == "Sanctioned" for p in parents)
    rev = attr(corp, "revenue_억")
    late = attr(corp, "late_payments") or 0
    z = 1.5 + (0.01 * rev if rev is not None else -0.4) - 0.9 * late
    prob = 1.0 / (1.0 + math.exp(-z))
    if sanctioned:
        decision = "REJECT (정책 차단: 제재 모회사 전이 추론)"
    elif prob >= 0.70:
        decision = f"APPROVE (ML 확률 {prob*100:.1f}%)"
    else:
        decision = f"REVIEW (ML 확률 {prob*100:.1f}%)"
    print(f"{corp} | 매출={str(rev):<4} | 제재계열={str(sanctioned):<5} | ML확률={prob*100:5.1f}% | 최종={decision}")


if __name__ == "__main__":
    print("=== 사례 02: 온톨로지 전이추론 + OWA(None) + ML + 정책 가드레일 ===")
    for c in ["CorpA", "CorpB", "CorpC"]:
        run_pipeline(c)
