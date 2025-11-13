import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import to_undirected
import numpy as np

# --- Step 1: Load ogbn-products dataset ---
dataset = PygNodePropPredDataset(name='ogbn-products', root='data/OGB')
data = dataset[0]

# Ensure undirected graph
edge_index = to_undirected(data.edge_index)
num_nodes = data.num_nodes
num_edges = edge_index.size(1) // 2  # undirected edges

# --- Step 2: Build CSR arrays (xadj, adjncy) ---
adj_list = [[] for _ in range(num_nodes)]
for src, dst in edge_index.t().numpy():
    adj_list[src].append(dst)
    adj_list[dst].append(src)  # undirected

xadj = [0]
adjncy = []
for neighbors in adj_list:
    adjncy.extend(neighbors)
    xadj.append(len(adjncy))

# --- Step 3: Save graph_data/graph_data.txt ---
with open("graph_data/graph_data_products.txt", "w") as f:
    f.write(f"{num_nodes}\n")
    f.write(" ".join(map(str, xadj)) + "\n")
    f.write(" ".join(map(str, adjncy)) + "\n")

print(f"Saved ogbn-products graph to 'graph_data/graph_data_products.txt' with {num_nodes} nodes and {num_edges} edges")

# --- Step 4: Save training nodes ---
split_idx = dataset.get_idx_split()
train_nodes = split_idx['train'].numpy()
# print(len(train_nodes))
with open("train_nodes/train_nodes_products.txt", "w") as f:
    for node in train_nodes:
        f.write(f"{node}\n")

print(f"Saved {len(train_nodes)} training nodes to 'train_nodes_products.txt'")

# --- Step 5: Save node labels ---
labels = data.y.squeeze().numpy()
with open("node_labels/node_labels_products.txt", "w") as f:
    for label in labels:
        f.write(f"{label}\n")

print(f"Saved labels for {num_nodes} nodes to 'node_labels_products.txt'")


edge_index = data.edge_index
n = int(num_nodes*0.1)
out_degrees = torch.bincount(edge_index[0], minlength=num_nodes).numpy()
top_nodes = np.argsort(-out_degrees)[:n]
top_values = out_degrees[top_nodes]

with open("cached_nodes/cached_nodes_products.txt", "w") as f:
    for node, deg in zip(top_nodes, top_values):
        f.write(f"{node}\n")

