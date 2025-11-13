import argparse
import torch
from torch_geometric.datasets import Planetoid, Reddit, WikipediaNetwork
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.utils import to_networkx, subgraph, to_undirected
import matplotlib.pyplot as plt
import networkx as nx
import os
import random
from torch_geometric.data import Data
from torch_geometric.datasets import WikiCS
# -----------------------------
# 1. Parse command-line argument
# -----------------------------
parser = argparse.ArgumentParser(description='Plot subgraph around training nodes')
parser.add_argument('--dataset', type=str, required=True, help='Dataset to load')
args = parser.parse_args()

print(f"Loading dataset: {args.dataset}")

# -----------------------------
# 2. Load dataset
# -----------------------------
if args.dataset.lower() == "cora":
    dataset = Planetoid(root='data/Cora', name='Cora')
    data = dataset[0]
    train_mask = data.train_mask
elif args.dataset.lower() == "arxiv":
    dataset = PygNodePropPredDataset(name='ogbn-arxiv', root='data/OGBN-Arxiv')
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[split_idx['train']] = True
elif args.dataset.lower() == "products":
    dataset = PygNodePropPredDataset(name='ogbn-products', root='data/OGB')
    data = dataset[0]
    split_idx = dataset.get_idx_split()
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    train_mask[split_idx['train']] = True
elif args.dataset.lower() == "reddit":
    dataset = Reddit(root='data/Reddit')
    data = dataset[0]
    train_mask = data.train_mask
elif args.dataset.lower() == "wiki":
    dataset = WikipediaNetwork(root='data/wiki', name='chameleon')
    data = dataset[0]
    train_mask = data.train_mask
elif args.dataset.lower() == "wiki-cs":
    dataset = WikiCS(root='data/WikiCS')
    data = dataset[0] 
    train_mask = data.train_mask
else:
    print("Unknown dataset. Exiting.")
    exit(1)

print(f"Dataset loaded: {args.dataset}, Nodes={data.num_nodes}, Edges={data.edge_index.size(1)}")


train_nodes_all = torch.where(train_mask)[0].tolist()
num_sample = min(10, len(train_nodes_all))
train_nodes = random.sample(train_nodes_all, num_sample)
# print(f"Selected training nodes: {train_nodes}")

edge_index = data.edge_index

# Build adjacency list for quick neighbor lookup
adj_dict = {}
src, dst = edge_index
for u, v in zip(src.tolist(), dst.tolist()):
    adj_dict.setdefault(u, set()).add(v)


nodes_to_include = set(train_nodes)
for node in train_nodes:
    neighbors_1 = adj_dict.get(node, set())
    nodes_to_include.update(neighbors_1)
    for n1 in neighbors_1:
        neighbors_2 = adj_dict.get(n1, set())
        nodes_to_include.update(neighbors_2)

nodes_to_include = torch.tensor(sorted(nodes_to_include))

sub_edge_index, _ = subgraph(nodes_to_include, edge_index, relabel_nodes=True)
print(f"Subgraph: Nodes={nodes_to_include.size(0)}, Edges={sub_edge_index.size(1)}")
num_nodes = nodes_to_include.size(0)
sub_data = Data(edge_index=sub_edge_index, num_nodes=num_nodes)

G_sub = to_networkx(sub_data, to_undirected=data.is_directed)

output_dir = "plots-graph"
os.makedirs(output_dir, exist_ok=True)
subgraph_path = os.path.join(output_dir, f"{args.dataset}_2hop_subgraph.png")

plt.figure(figsize=(8, 8))
pos = nx.spring_layout(G_sub, seed=42)
node_colors = ['red' if i < num_sample else 'skyblue' for i in range(len(G_sub.nodes()))]
nx.draw(G_sub, pos, node_size=40, node_color=node_colors, edge_color='gray', alpha=0.7)
plt.title(f"{args.dataset} 2-hop Subgraph (around training nodes)")
plt.savefig(subgraph_path)
plt.close()

print(f"✅ 2-hop subgraph saved to: {subgraph_path}")
