from torch_geometric.datasets import Flickr
import torch
import numpy as np
from torch_geometric.utils import to_undirected

# Load dataset
dataset = Flickr(root='data/flickr')
data = dataset[0]

edge_index = data.edge_index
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

with open("graph_data/graph_data_flickr.txt", "w") as f:
    f.write(f"{num_nodes}\n")
    f.write(" ".join(map(str, xadj)) + "\n")
    f.write(" ".join(map(str, adjncy)) + "\n")

if data.is_directed():
    print("flickr is directed graph so generating another set of graph data")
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

    with open("graph_data/graph_data_flickr_directed.txt", "w") as f:
        f.write(f"{num_nodes}\n")
        f.write(" ".join(map(str, xadj)) + "\n")
        f.write(" ".join(map(str, adjncy)) + "\n")


train_mask = data.train_mask
train_nodes = np.unique(train_mask.nonzero(as_tuple=True)[0].numpy())

with open("train_nodes/train_nodes_flickr.txt", "w") as f:
    for node in train_nodes:
        f.write(f"{node}\n")

# Node labels
labels = data.y.squeeze().numpy()
with open("node_labels/node_labels_flickr.txt", "w") as f:
    for label in labels:
        f.write(f"{label}\n")


edge_index = data.edge_index
n = int(num_nodes*0.2)
out_degrees = torch.bincount(edge_index[0], minlength=num_nodes).numpy()
top_nodes = np.argsort(-out_degrees)[:n]
top_values = out_degrees[top_nodes]

# Save to file
with open("cached_nodes/cached_nodes_flickr.txt", "w") as f:
    for node, deg in zip(top_nodes, top_values):
        f.write(f"{node}\n")
print(f"✅ Saved flickr graph, {len(train_nodes)} training nodes, and labels. num nodes {num_nodes} and number of cached nodes {n} edges {edge_index.size(1)}")