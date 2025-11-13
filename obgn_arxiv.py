from ogb.nodeproppred import PygNodePropPredDataset
import torch
import numpy as np
from torch_geometric.utils import to_undirected

# Load dataset
dataset = PygNodePropPredDataset(name='ogbn-arxiv', root='data/OGBN-Arxiv')
data = dataset[0]

# Convert edges to undirected
edge_index = to_undirected(data.edge_index)
num_nodes = data.num_nodes

# Build CSR arrays
adj_list = [[] for _ in range(num_nodes)]
for src, dst in edge_index.t().numpy():
    adj_list[src].append(dst)
    adj_list[dst].append(src)

xadj = [0]
adjncy = []
for neighbors in adj_list:
    adjncy.extend(neighbors)
    xadj.append(len(adjncy))

with open("graph_data/graph_data_arxiv.txt", "w") as f:
    f.write(f"{num_nodes}\n")
    f.write(" ".join(map(str, xadj)) + "\n")
    f.write(" ".join(map(str, adjncy)) + "\n")

if data.is_directed():
    print("arxiv is directed graph so generating another set of graph data")
    edge_index = data.edge_index
    num_nodes = data.num_nodes

    # Build CSR arrays
    adj_list = [[] for _ in range(num_nodes)]
    for src, dst in edge_index.t().numpy():
        adj_list[src].append(dst)

    xadj = [0]
    adjncy = []
    for neighbors in adj_list:
        adjncy.extend(neighbors)
        xadj.append(len(adjncy))

    with open("graph_data/graph_data_arxiv_directed.txt", "w") as f:
        f.write(f"{num_nodes}\n")
        f.write(" ".join(map(str, xadj)) + "\n")
        f.write(" ".join(map(str, adjncy)) + "\n")


# --- Correct way to get training nodes ---
split_idx = dataset.get_idx_split()
train_nodes = split_idx['train'].numpy()

with open("train_nodes/train_nodes_arxiv.txt", "w") as f:
    for node in train_nodes:
        f.write(f"{node}\n")

# Node labels
labels = data.y.squeeze().numpy()
with open("node_labels/node_labels_arxiv.txt", "w") as f:
    for label in labels:
        f.write(f"{label}\n")

print(f"✅ Saved OGBN-Arxiv graph, {len(train_nodes)} training nodes, and labels.")

edge_index = data.edge_index
n = int(num_nodes*0.2)
out_degrees = torch.bincount(edge_index[0], minlength=num_nodes).numpy()
top_nodes = np.argsort(-out_degrees)[:n]
top_values = out_degrees[top_nodes]

# Save to file
with open("cached_nodes/cached_nodes_arxiv.txt", "w") as f:
    for node, deg in zip(top_nodes, top_values):
        f.write(f"{node}\n")

print(f"✅ Saved top {n} nodes with highest degrees to top_degree_nodes.txt")