import argparse
from ogb.nodeproppred import PygNodePropPredDataset
import torch
from torch_geometric.utils import to_undirected
import matplotlib.pyplot as plt
import numpy as np
import os
from torch_geometric.datasets import Planetoid, Reddit, WikipediaNetwork, Reddit2, Flickr,CitationFull
from types import SimpleNamespace
from torch_geometric.datasets import TUDataset
from torch_geometric.datasets import WikiCS
import csv 
# dataset_names = ["wiki-cs","protein","cora", "arxiv", "products", "reddit", "wiki", "reddit2", "flickr", "livejournal", "cora-full"]
# dataset_names = ["pub-med"]
filename = "summary_graphs.csv"
header = ["Graph", "Num_Nodes", "Num_edges", "Max_degree", "Avg degree", "Min_degree"]
file_exists = os.path.exists(filename)
dataset_names = ["arxiv", "products", "reddit"]
def make_histogram(data, name):
    if name != "livejournal" and name != "protein":
        if data.is_directed():
            print("graph is directed")
        else: 
            print("graph us undirected")
    num_nodes = data.num_nodes
    degrees = torch.bincount(data.edge_index[0], minlength=num_nodes)
    print(f"Nodes: {num_nodes}, Edges: {data.edge_index.size(1)}")
    data_to_append = [
        name, 
        f"{num_nodes}", 
        f"{data.edge_index.size(1)}", 
        f"{degrees.max().item()}", 
        f"{degrees.float().mean().item():.2f}",
        f"{degrees.min().item()}"
    ]

    write_header = True
    if os.path.exists(filename):
        with open(filename, mode="r", newline="") as file:
            reader = csv.reader(file)
            first_row = next(reader, None)
            if first_row == header:
                write_header = False  

    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        
        if write_header:
            writer.writerow(header)
            print("Header written to file.")
        
        writer.writerow(data_to_append)
        print("1 row appended to file.")
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, f"{name}_degree_histogram.png")

    plt.figure(figsize=(8,5))
    counts, bins, patches = plt.hist(degrees.numpy(), bins=50, log=True, color='skyblue', edgecolor='black')

    for count, patch in zip(counts, patches):
        if count > 0:
            height = patch.get_height()
            plt.text(patch.get_x() + patch.get_width()/2, height, f'{int(count)}',
                    ha='center', va='bottom', fontsize=8, rotation=90)

    plt.xlabel('Node degree')
    plt.ylabel('Number of nodes (log scale)')
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    print(f"Degree histogram saved to: {plot_path}")


    
for name in dataset_names:
    print(f"Loading dataset: {name}")
    
    if name == "cora":
        dataset = Planetoid(root='data/Cora', name='Cora')
        data = dataset[0]   
    if name == "cora-full":
        dataset = CitationFull(root='data/Cora-Full', name='Cora')
        data = dataset[0]
    if name == "pub-med":
        dataset = CitationFull(root='data/PubMed', name='PubMed')
        data = dataset[0]  
    elif name == "arxiv":
        dataset = PygNodePropPredDataset(name='ogbn-arxiv', root='data/OGBN-Arxiv')
        data = dataset[0]
    
    elif name == "products":
        dataset = PygNodePropPredDataset(name='ogbn-products', root='data/OGB')
        data = dataset[0]
    elif name == "protein":
        dataset = TUDataset(root='data/TUDataset', name='PROTEINS')
        edge_list = []
        node_offset = 0
        for g in dataset:
            edge_list.append(g.edge_index + node_offset)
            node_offset += g.num_nodes
        edge_index = torch.cat(edge_list, dim=1)
        num_nodes = node_offset
        data = SimpleNamespace(edge_index=edge_index, num_nodes=num_nodes)  


    elif name == "reddit":
        dataset = Reddit(root='data/Reddit')
        data = dataset[0]
    
    elif name == "wiki":
        dataset = WikipediaNetwork(root='data/wiki', name='squirrel')
        data = dataset[0]
    elif name == "wiki-cs":
        dataset = WikiCS(root='data/WikiCS')
        data = dataset[0] 
    elif name == "reddit2":
        dataset = Reddit2(root='data/reddit2')
        data = dataset[0]
    
    elif name == "flickr":
        dataset = Flickr(root='data/flickr')
        data = dataset[0]
    
    elif name == "livejournal":
        edge_list_path = "data/LiveJournal/soc-LiveJournal1.txt"
        print("Loading LiveJournal edges...")
        edges = np.loadtxt(edge_list_path, dtype=np.int32).T  # shape (2, num_edges)
        edge_index = torch.tensor(edges, dtype=torch.long)
        num_nodes = edge_index.max().item() + 1
        data = SimpleNamespace(edge_index=edge_index, num_nodes=num_nodes)
    
    
    make_histogram(data, name)
    



