import torch
from torch_geometric.datasets import Planetoid,CitationFull
from torch_geometric.utils import to_undirected
import numpy as np
import argparse

parser = argparse.ArgumentParser(description='Plot subgraph around training nodes')
parser.add_argument('--dataset', type=str, required=True, help='Dataset to load')
args = parser.parse_args()
if args.dataset == "cora":
    dataset = Planetoid(root='data/Cora', name='Cora')
if args.dataset == "cora-full":
    dataset = CitationFull(root='data/Cora-Full', name='Cora')


data = dataset[0]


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

with open(f"graph_data/graph_data_{args.dataset}.txt", "w") as f:
    f.write(f"{num_nodes}\n")
    f.write(" ".join(map(str, xadj)) + "\n")
    f.write(" ".join(map(str, adjncy)) + "\n")

if data.is_directed():
    print(f"{args.dataset} is directed graph so generating another set of graph data")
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

    with open(f"graph_data/graph_data_{args.dataset}_directed.txt", "w") as f:
        f.write(f"{num_nodes}\n")
        f.write(" ".join(map(str, xadj)) + "\n")
        f.write(" ".join(map(str, adjncy)) + "\n")

num_nodes = data.num_nodes

if args.dataset == "cora-full":
    train_ratio = 0.6
    val_ratio = 0.2
    test_ratio = 0.1

    num_train = int(num_nodes * train_ratio)
    num_val = int(num_nodes * val_ratio)
    num_test = int(num_nodes * test_ratio)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    # Optionally, shuffle nodes before splitting
    perm = torch.randperm(num_nodes)

    train_mask[perm[:num_train]] = True
    val_mask[perm[num_train:num_train+num_val]] = True
    test_mask[perm[num_train+num_val:num_train+num_val+num_test]] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

train_mask = data.train_mask
train_nodes = np.unique(train_mask.nonzero(as_tuple=True)[0].numpy())


with open(f"train_nodes/train_nodes_{args.dataset}.txt", "w") as f:
    for node in train_nodes:
        f.write(f"{node}\n")

# Node labels
labels = data.y.squeeze().numpy()
with open(f"node_labels/node_labels_{args.dataset}.txt", "w") as f:
    for label in labels:
        f.write(f"{label}\n")

print(f"✅ Saved {args.dataset} graph, {len(train_nodes)} training nodes, and labels.")

edge_index = data.edge_index
n = int(num_nodes*0.2)
out_degrees = torch.bincount(edge_index[0], minlength=num_nodes).numpy()
top_nodes = np.argsort(-out_degrees)[:n]
top_values = out_degrees[top_nodes]

# Save to file
with open(f"cached_nodes/cached_nodes_{args.dataset}.txt", "w") as f:
    for node, deg in zip(top_nodes, top_values):
        f.write(f"{node}\n")

