"""
04. 그래프 중심성 4종(Degree, Betweenness, Closeness, PageRank) + Louvain 커뮤니티 탐지
- 필요 패키지: networkx
"""
import networkx as nx


def main():
    # Track 8-01 노트의 허브(H1, H2) + 브리지(M) 그래프
    G = nx.Graph()
    edges = [
        ("A", "H1"), ("B", "H1"), ("C", "H1"), ("D", "H1"),
        ("H1", "M"), ("M", "H2"),
        ("H2", "E"), ("H2", "F"), ("H2", "G"),
    ]
    G.add_edges_from(edges)

    deg = dict(G.degree())
    bet = nx.betweenness_centrality(G)
    clo = nx.closeness_centrality(G)
    pr = nx.pagerank(G)

    print("=== 1. 중심성 4종 비교 (H1=허브 vs M=브리지) ===")
    print(f"{'Node':<6} {'Degree':>6} {'Between':>9} {'Closeness':>10} {'PageRank':>10}")
    for node in sorted(G.nodes()):
        print(f"{node:<6} {deg[node]:>6d} {bet[node]:>9.3f} {clo[node]:>10.3f} {pr[node]:>10.3f}")

    # Track 8-02 Louvain 커뮤니티 탐지
    comms = nx.community.louvain_communities(G, seed=42)
    mod = nx.community.modularity(G, comms)
    print(f"\n=== 2. Louvain 커뮤니티 탐지 (Modularity Q = {mod:.3f}) ===")
    for i, c in enumerate(comms, 1):
        print(f"  커뮤니티 {i}: {sorted(c)}")


if __name__ == "__main__":
    main()
