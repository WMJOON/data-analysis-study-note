"""
Survival 02. 구독 이탈 생존 분석 — 우측 중도절단(Right Censoring) 포함 Kaplan-Meier 곡선
- 외부 패키지 없이 Python 표준 라이브러리만으로 실행 가능
"""


def kaplan_meier(records: list[tuple[int, int]]) -> list[tuple[int, float, int, int]]:
    """
    records: [(관측월, 이탈여부 1=이탈 / 0=중도절단)]
    반환: [(시점 t, 생존확률 S(t), 위험집단 n_i, 이탈수 d_i)]
    """
    times = sorted({t for t, e in records if e == 1})
    s = 1.0
    curve = [(0, 1.0, len(records), 0)]
    for t in times:
        at_risk = sum(1 for time, _ in records if time >= t)
        events = sum(1 for time, e in records if time == t and e == 1)
        s *= (1.0 - events / at_risk)
        curve.append((t, s, at_risk, events))
    return curve


def main():
    # 각 그룹 20명: (관측 개월 수, 1=이탈 / 0=아직 구독중[우측 중도절단])
    onboarded = [
        (1, 1), (2, 0), (3, 1), (3, 0), (4, 0), (5, 1), (5, 0), (6, 0),
        (6, 0), (6, 0), (6, 0), (6, 0), (6, 0), (6, 0), (6, 0), (6, 0),
        (6, 0), (6, 0), (6, 0), (6, 0),
    ]
    not_onboarded = [
        (1, 1), (1, 1), (1, 1), (1, 1), (2, 1), (2, 1), (2, 1), (2, 0),
        (3, 1), (3, 1), (3, 0), (4, 1), (4, 0), (5, 1), (5, 0), (6, 0),
        (6, 0), (6, 0), (6, 0), (6, 0),
    ]

    print("=== 구독 이탈 Kaplan-Meier 생존 곡선 (온보딩 완료 vs 미완료, 중도절단 포함) ===")
    for name, grp in [("온보딩 완료 (n=20)", onboarded), ("온보딩 미완료 (n=20)", not_onboarded)]:
        curve = kaplan_meier(grp)
        naive_churn = sum(e for _, e in grp) / len(grp)
        print(f"\n[{name}] 단순 이탈률(중도절단 무시)={naive_churn*100:.1f}%")
        for t, s, n_i, d_i in curve:
            print(f"  {t}개월차: 위험집단={n_i:2d}명, 이탈={d_i}명 -> 생존확률 S(t) = {s*100:5.1f}%")


if __name__ == "__main__":
    main()
