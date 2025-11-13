import pandas as pd
import networkx as nx
import os
import argparse
import matplotlib.pyplot as plt

argparser = argparse.ArgumentParser("Analyse cut edges and save outputs.")
argparser.add_argument('--dataset', type=str, required=True)
argparser.add_argument('--partitions', type=str, required=True)
args = argparser.parse_args()

filename = f"cut-edges/cut_edges_{args.dataset}.txt"
df = pd.read_csv(
    filename,
    sep="\s+",
    header=None,
    names=["node1", "node2", "part1", "part2"],
    dtype={"node1": int, "node2": int, "part1": int, "part2": int},
    engine="python"
)

swap_mask = df["part1"] > df["part2"]
df.loc[swap_mask, ["part1", "part2"]] = df.loc[swap_mask, ["part2", "part1"]].values

df = df.drop_duplicates().sort_values(by=["part1", "part2"]).reset_index(drop=True)

edge_weights = df.groupby(["part1", "part2"]).size().reset_index(name="weight")
total_weight = edge_weights["weight"].sum()
print(f"Total edges (sum of weights): {total_weight}")
print(f"Unique partition edges: {len(edge_weights)}")

edges_csv_dir = "results-cuts"
os.makedirs(edges_csv_dir, exist_ok=True)
edges_csv = os.path.join(edges_csv_dir, f"edge_weights_{args.dataset}_{args.partitions}.csv")
edge_weights.to_csv(edges_csv, index=False)
print(f"Saved edge weights to {edges_csv}")


G = nx.Graph()
for _, row in edge_weights.iterrows():
    G.add_edge(row["part1"], row["part2"], weight=row["weight"])

print(f"Graph edges: {len(G.edges)}")

graph_img_file = os.path.join(edges_csv_dir, f"graph_{args.dataset}_{args.partitions}.png")
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G, seed=42) 

nx.draw_networkx_nodes(G, pos, node_size=500, node_color='skyblue')

weights = [G[u][v]['weight'] for u, v in G.edges()]
nx.draw_networkx_edges(G, pos, width=0.1, edge_color='gray')

edge_labels = {(u, v): G[u][v]['weight'] for u, v in G.edges()}
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=10)

nx.draw_networkx_labels(G, pos, font_size=12, font_color='black')

plt.title(f"Partition Graph: {args.dataset}")
plt.axis('off')
plt.tight_layout()
plt.savefig(graph_img_file, dpi=300)
plt.close()
print(f"Graph image with edge weights saved to {graph_img_file}")


border_dir = os.path.join("results-cuts", "border_nodes_"+args.dataset+args.partitions)
os.makedirs(border_dir, exist_ok=True)

for (p1, p2), group in df.groupby(["part1", "part2"]):
    nodes_p1 = sorted(set(group["node1"].tolist() + group["node2"].tolist()))
    out_file = os.path.join(border_dir, f"{p1}_{p2}.txt")
    with open(out_file, "w") as f:
        for node in nodes_p1:
            f.write(f"{node}\n")

print(f"Border node files saved in {border_dir}")
