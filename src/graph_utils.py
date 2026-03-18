import os
import subprocess
import kahip
from typing import List
import numpy as np

#build k-NN graph using the C++ IVFFlat executable from project1
def build_knn_graph(data: np.ndarray,k: int, data_path: str, data_type: str, search_exec: str = "./project1/search",
                    kclusters: int = 50, nprobe: int = 5, seed: int = 1, knn_out_path: str | None = None,
) -> List[List[int]]:
    
    n = data.shape[0]
    if knn_out_path is None:
        knn_out_path = "knn_ivf_tmp.txt"
    cmd = [
        search_exec,
        "-d", data_path,
        "-q", data_path,
        "-type", data_type,
        "-ivfflat",
        "-kclusters", str(kclusters),
        "-nprobe", str(nprobe),
        "-N", str(k),
        "-seed", str(seed),
        "-knn_graph_out", knn_out_path,
    ]
    #execute command
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"IVFFlat executable failed with code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n\nstderr:\n{result.stderr}"
        )
    
    if not os.path.exists(knn_out_path):
        raise FileNotFoundError(f"kNN graph file not found: {knn_out_path}")

    neighbors: List[List[int]] = [[] for _ in range(n)]
    with open(knn_out_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            qi = int(parts[0])
            ids = [int(x) for x in parts[1:]]
            if qi < 0 or qi >= n:
                raise ValueError(f"query index {qi} out of range 0..{n-1}")
            neighbors[qi] = ids

    #check all points have neighbors
    for i in range(n):
        if not neighbors[i]:
            raise ValueError(f"point {i} has no neighbors in kNN graph file")

    return neighbors

# Symmetrize the ΚNN graph and assign weights
def symmetrize_and_weight_knn(neighbors):
    #directed -> undirected with weights
    n = len(neighbors)
    nbr_sets = [set(lst) for lst in neighbors]
    adj_dicts = [dict() for _ in range(n)]

    #build undirected weighted graph
    for i in range(n):
        for j in neighbors[i]:
            if j < 0 or j >= n or i == j:
                continue
            if i < j:
                mutual = i in nbr_sets[j] #check if edge is mutual
                w = 2 if mutual else 1
                #update both sides
                if w > adj_dicts[i].get(j, 0):
                    adj_dicts[i][j] = w
                if w > adj_dicts[j].get(i, 0):
                    adj_dicts[j][i] = w
            else:
                continue

    adj, w = [], []
    for i in range(n):
        neighs = sorted(adj_dicts[i].keys()) 
        weights = [adj_dicts[i][j] for j in neighs] #get weights in the same order
        adj.append(neighs)
        w.append(weights)

    return adj, w

# Convert adjacency list and weights to CSR format for KaHIP
def to_csr_for_kahip(adj, w):
    #build CSR arrays for KaHIP
    n = len(adj)

    #vertex weights (all 1)
    vwgt = [1] * n
    xadj = [0] * (n + 1)
    adjncy = []
    adjcwgt = []

    curr = 0
    #build CSR
    for i in range(n):
        neighs = adj[i]
        weights = w[i]
        if len(neighs) != len(weights):
            raise ValueError(f"len(adj[{i}]) != len(w[{i}])")

        #update CSR arrays
        curr += len(neighs)
        xadj[i + 1] = curr
        adjncy.extend(neighs)
        adjcwgt.extend(weights)

    return vwgt, xadj, adjncy, adjcwgt

#KAHIP Partition
def kahip_partition(vwgt, xadj, adjncy, adjcwgt, num_parts, imbalance=0.03, mode=2):
    suppress_output = 0  
    seed = 0   

    edgecut, labels = kahip.kaffpa(vwgt, xadj, adjncy, adjcwgt, num_parts, imbalance, suppress_output, seed, mode)

    return labels