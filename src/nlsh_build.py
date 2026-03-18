import argparse
import numpy as np
import torch

from dataset_parser import load_dataset
from graph_utils import (
    build_knn_graph,
    symmetrize_and_weight_knn,
    to_csr_for_kahip,
    kahip_partition,
)
from models import build_mlp, train_model


def parse_args():
    p = argparse.ArgumentParser("Neural LSH - build index")

    # input / output
    p.add_argument("-d", "--data", required=True, help="input dataset file")
    p.add_argument("-i", "--index", required=True, help="output index path (prefix)")
    p.add_argument("-type", choices=["sift", "mnist"], required=True)

    # graph / KaHIP params
    p.add_argument("--knn", type=int, default=10)
    p.add_argument("-m", type=int, default=100, help="number of parts for KaHIP")
    p.add_argument("--imbalance", type=float, default=0.03)
    p.add_argument("--kahip_mode", type=int, default=2)  # 0=FAST,1=ECO,2=STRONG

    # training params (later)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--nodes", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=1)

    # IVFFlat params
    p.add_argument("--kclusters", type=int, default=50)
    p.add_argument("--nprobe", type=int, default=5)
    p.add_argument("--search_exec", default="./project1/search")

    return p.parse_args()


def main():
    args = parse_args()

    # load dataset
    print("[build] loading dataset...")
    data = load_dataset(args.data, args.type)
    n, d = data.shape
    print(f"[build] dataset loaded: n={n}, dim={d}")

    # build k-NN graph with IVFFlat (C++)
    print("[build] building k-NN graph (IVFFlat)...")
    neighbors = build_knn_graph(
        data=data,
        k=args.knn,
        data_path=args.data,
        data_type=args.type,
        search_exec=args.search_exec,
        kclusters=args.kclusters,
        nprobe=args.nprobe,
        seed=args.seed,
        knn_out_path="knn_ivf_tmp.txt",
    )
    print("[build] k-NN graph done")

    # symmetrize + weights
    print("[build] symmetrizing graph...")
    adj, w = symmetrize_and_weight_knn(neighbors)
    print("[build] symmetrization done")

    # CSR conversion
    print("[build] converting to CSR...")
    vwgt, xadj, adjncy, adjcwgt = to_csr_for_kahip(adj, w)
    print("[build] CSR done")
    print(f"[build] |V|={len(vwgt)}, |E|={len(adjncy)}")

    # KaHIP partition
    print("[build] running KaHIP...")
    labels = kahip_partition(
        vwgt, xadj, adjncy, adjcwgt,
        num_parts=args.m,
        imbalance=args.imbalance,
        mode=args.kahip_mode,
    )
    labels = np.asarray(labels, dtype=np.int32)
    print("[build] KaHIP done")
    print(f"[build] labels shape: {labels.shape}, parts used: {len(set(labels.tolist()))}")

    num_parts = int(labels.max()) + 1  
    print(f"[build] num_parts (bins) = {num_parts}")

    # build and train MLP
    model = build_mlp(
        input_dim=d,
        num_classes=num_parts,
        hidden_dim=args.nodes,
        num_layers=args.layers,
        seed=args.seed,
    )

    print("[build] training MLP...")
    model = train_model(model, data, labels, args)
    print("[build] MLP training done")
    print("[build] building inverted file (buckets)...")

    buckets = [
        np.where(labels == p)[0].astype(np.int32)
        for p in range(num_parts)
    ]
    buckets_arr = np.array(buckets, dtype=object)

    # save trained MLP weights
    index_prefix = args.index
    model_path = index_prefix + "_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"[build] saved MLP model to {model_path}")

    # save inverted file + basic metadata about the index
    invfile_path = index_prefix + "_invfile.npz"
    np.savez(
        invfile_path,
        buckets=buckets_arr,
        num_parts=num_parts,
        dim=d,
        data_type=args.type,
        nodes=args.nodes,
        layers=args.layers,
        seed=args.seed,
    )
    print(f"[build] saved inverted file to {invfile_path}")
    print("[build] done.")

if __name__ == "__main__":
    main()
