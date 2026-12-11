"""
Document AI 02. 세금계산서 OCR(CER: 치환/삽입/삭제 분해) + KIE(Entity F1/ANLS) + SHACL 규칙 검증
- 외부 패키지 없이 Python 표준 라이브러리만으로 실행 가능
"""


def levenshtein_ops(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """편집 거리와 치환(S)·삭제(D)·삽입(I) 횟수 분해"""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # 역추적
    i, j = m, n
    sub = ins = dele = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return dp[m][n], sub, dele, ins


def anls_score(ref: str, hyp: str, threshold: float = 0.5) -> float:
    dist, _, _, _ = levenshtein_ops(ref, hyp)
    nl = dist / max(len(ref), len(hyp), 1)
    return 1.0 - nl if nl < threshold else 0.0


def main():
    # 세금계산서 4개 핵심 필드 (정답 vs OCR/KIE 추출 결과)
    fields = [
        ("사업자번호", "123-45-67890", "123-45-6789O"),   # 0 -> O 치환(S=1)
        ("공급가액",   "1000000",      "1000000"),        # 완전 일치
        ("부가세액",   "100000",       "10000"),          # 0 하나 누락(D=1)
        ("합계금액",   "1100000",      "1100000"),        # 완전 일치
    ]

    print("=== 1. 필드별 OCR CER(S/D/I 분해) 및 KIE 정확 일치 vs ANLS ===")
    tot_chars = tot_dist = tot_s = tot_d = tot_i = 0
    exact_hits = 0
    anls_sum = 0.0
    for name, ref, hyp in fields:
        dist, s, d, ins = levenshtein_ops(ref, hyp)
        cer = dist / len(ref)
        exact = ref == hyp
        anls = anls_score(ref, hyp)
        exact_hits += int(exact)
        anls_sum += anls
        tot_chars += len(ref)
        tot_dist += dist
        tot_s += s
        tot_d += d
        tot_i += ins
        print(f"  {name:<6}: 정답={ref:<13} 추출={hyp:<13} | CER={cer*100:5.1f}% (S={s},D={d},I={ins}) | Exact={exact!s:<5} | ANLS={anls:.3f}")

    print(f"\n전체 요약: Overall CER={tot_dist/tot_chars*100:.2f}% (S={tot_s}, D={tot_d}, I={tot_i})")
    print(f"           Exact Entity Acc={exact_hits/len(fields)*100:.1f}% vs Mean ANLS={anls_sum/len(fields):.3f}")

    # 2. 사후 SHACL / 도메인 규칙 검증 (산술 정합성 + 정규식)
    extracted = {name: hyp for name, _, hyp in fields}
    print("\n=== 2. 사후 규칙(SHACL/산술) 자동 검수 게이트 ===")
    if not extracted["사업자번호"].replace("-", "").isdigit():
        print("  [FAIL] 사업자번호: 숫자 이외 문자('O') 감지 -> 자동 보정(O->0) 또는 사람 검수")
    sup, vat, tot = int(extracted["공급가액"]), int(extracted["부가세액"]), int(extracted["합계금액"])
    if sup + vat != tot:
        print(f"  [FAIL] 산술 불일치: 공급가액({sup:,}) + 부가세({vat:,}) != 합계({tot:,}) -> 부가세 누락 즉시 적발!")


if __name__ == "__main__":
    main()
