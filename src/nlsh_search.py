import argparse
import time
import numpy as np
import torch
from dataset_parser import load_dataset, load_queries
from models import build_mlp


def parse_args():
    p = argparse.ArgumentParser("Neural LSH - search")
    # input / output files
    p.add_argument("-d", "--data", required=True, help="dataset file (same as for index)")
    p.add_argument("-q", "--queries", required=True, help="query file")
    p.add_argument("-i", "--index", required=True, help="index prefix (from nlsh_build)")
    p.add_argument("-o", "--output", required=True, help="output file path")
    p.add_argument("-type", choices=["sift", "mnist"], required=True)
    # main search parameters
    p.add_argument("-N", type=int, default=1, help="number of nearest neighbors (k)")
    p.add_argument("-R", type=float, default=-1.0, help="range radius R")
    p.add_argument("-T", type=int, default=5, help="how many bins (parts) to probe")
    # kept only to match the spec
    p.add_argument(
        "-range",
        choices=["true", "false"],
        default="true",
        help="whether to run range-search (R-near neighbors)",
    )
    # MLP settings – must match nlsh_build.py
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--nodes", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)

    return p.parse_args()

# load inverted file and metadata saved by nlsh_build
def load_index(prefix: str):
    inv = np.load(prefix + "_invfile.npz", allow_pickle=True)

    buckets = inv["buckets"]
    num_parts = int(inv["num_parts"])
    dim = int(inv["dim"])
    data_type = str(inv["data_type"])

    files = getattr(inv, "files", [])
    nodes = int(inv["nodes"]) if "nodes" in files else 64
    layers = int(inv["layers"]) if "layers" in files else 3
    seed = int(inv["seed"]) if "seed" in files else 1

    return buckets, num_parts, dim, data_type, nodes, layers, seed

# build an MLP with the same architecture as in build phase and load its trained weights
def load_trained_model(prefix: str, input_dim: int, num_parts: int, nodes: int, layers: int, seed: int):
    model = build_mlp(input_dim=input_dim, num_classes=num_parts, hidden_dim=nodes, num_layers=layers, seed=seed)
    state_dict = torch.load(prefix + "_model.pth", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

# given a single query vector q_vec, return indices of the top-T bins according to the MLP softmax probabilities
def predict_top_bins(model, q_vec: np.ndarray, T: int):
    with torch.no_grad():
        x = torch.from_numpy(q_vec.astype(np.float32))
        logits = model(x).squeeze(0)
        probs = torch.softmax(logits, dim=0).numpy()
    T = min(T, probs.shape[0])
    top = np.argpartition(-probs, T - 1)[:T]
    return top[np.argsort(-probs[top])]

# exact k-NN over the whole dataset using L2 distance
def brute_force_knn(data: np.ndarray, q: np.ndarray, N: int):
    diff = data - q
    dist2 = np.sum(diff * diff, axis=1)
    N = min(N, data.shape[0])
    idx = np.argpartition(dist2, N - 1)[:N]
    idx = idx[np.argsort(dist2[idx])]
    dists = np.sqrt(dist2[idx])
    return idx, dists

# exact range search over the whole dataset
def brute_force_range(data: np.ndarray, q: np.ndarray, R: float):
    diff = data - q
    dist2 = np.sum(diff * diff, axis=1)
    mask = dist2 <= (R * R)
    ids = np.where(mask)[0]
    dists = np.sqrt(dist2[mask])
    order = np.argsort(dists)
    return ids[order], dists[order]

# approximate k-NN restricted only to candidate ids, which come from the T bins predicted by the MLP
def approx_knn_in_buckets(data: np.ndarray, q: np.ndarray, cand: np.ndarray, N: int):
    if cand.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    sub = data[cand]
    diff = sub - q
    dist2 = np.sum(diff * diff, axis=1)
    N = min(N, sub.shape[0])
    idx_local = np.argpartition(dist2, N - 1)[:N]
    idx_local = idx_local[np.argsort(dist2[idx_local])]
    ids = cand[idx_local]
    dists = np.sqrt(dist2[idx_local])
    return ids, dists

# approximate range search restricted to candidate ids
def approx_range_in_buckets(data: np.ndarray, q: np.ndarray, cand: np.ndarray, R: float):
    if cand.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    sub = data[cand]
    diff = sub - q
    dist2 = np.sum(diff * diff, axis=1)
    mask = dist2 <= (R * R)
    ids = cand[mask]
    dists = np.sqrt(dist2[mask])
    order = np.argsort(dists)
    return ids[order], dists[order]


def main():
    args = parse_args()

    # default R if not given
    if args.R < 0:
        args.R = 2000.0 if args.type == "mnist" else 2800.0
    R = args.R

    do_range = (args.range == "true")

    # load data & queries
    print("[search] loading dataset...")
    data = load_dataset(args.data, args.type)
    n, d = data.shape
    print(f"[search] dataset loaded: n={n}, dim={d}")

    print("[search] loading queries...")
    queries = load_queries(args.queries, args.type)
    nq, dq = queries.shape
    print(f"[search] queries loaded: nq={nq}, dim={dq}")
    if dq != d:
        raise ValueError(f"dim mismatch: data dim={d}, queries dim={dq}")

    # load index
    print("[search] loading index...")
    buckets, num_parts, dim_idx, dtype_idx, saved_nodes, saved_layers, saved_seed = load_index(args.index)

    if dim_idx != d:
        raise ValueError(f"dim mismatch with index: index dim={dim_idx}, data dim={d}")
    if dtype_idx != args.type:
        print(f"[search] WARNING: index data_type={dtype_idx}, but you passed -type {args.type}")
    print(f"[search] num_parts={num_parts}")

    if (saved_nodes != args.nodes) or (saved_layers != args.layers):
        print(f"[search] note: overriding args.nodes/args.layers " f"to match saved model: nodes={saved_nodes}, layers={saved_layers}")
        args.nodes = saved_nodes
        args.layers = saved_layers
    args.seed = saved_seed

    # load MLP
    print("[search] loading MLP model...")
    model = load_trained_model(args.index, d, num_parts, args.nodes, args.layers, args.seed)
    print("[search] model loaded.")

    # search loop
    sum_recall_N = sum_AF = sum_t_approx = sum_t_true = 0.0
    sum_recall_R = 0.0
    count_R = 0

    with open(args.output, "w", encoding="utf-8") as out_f:
        out_f.write("NeuralLSH [Neural LSH]\n")

        for qi, q in enumerate(queries):
            # predict top-T bins and gather candidates
            top_bins = predict_top_bins(model, q, args.T)
            if len(top_bins):
                cand = np.concatenate([buckets[int(b)] for b in top_bins])
            else:
                cand = np.arange(n, dtype=int)
            if cand.size == 0:
                cand = np.arange(n, dtype=int)
            cand = np.unique(cand.astype(int))

            # approximate k-NN
            t0 = time.perf_counter()
            approx_ids, approx_dists = approx_knn_in_buckets(data, q, cand, args.N)
            t1 = time.perf_counter()
            sum_t_approx += (t1 - t0)

            # true k-NN
            t0 = time.perf_counter()
            true_ids, true_dists = brute_force_knn(data, q, args.N)
            t1 = time.perf_counter()
            sum_t_true += (t1 - t0)

            # recall@N
            if true_ids.size > 0 and approx_ids.size > 0:
                inter = len(set(true_ids.tolist()) & set(approx_ids.tolist()))
                sum_recall_N += inter / true_ids.size

            # AF
            if approx_dists.size > 0 and true_dists.size > 0 and true_dists[0] > 0:
                sum_AF += float(approx_dists[0]) / float(true_dists[0])

            # range
            approx_R_ids = np.array([], dtype=int)
            if do_range and R > 0:
                true_R_ids, _ = brute_force_range(data, q, R)
                approx_R_ids, _ = approx_range_in_buckets(data, q, cand, R)
                if true_R_ids.size > 0:
                    inter_R = len(set(true_R_ids.tolist()) & set(approx_R_ids.tolist()))
                    sum_recall_R += inter_R / true_R_ids.size
                    count_R += 1

            # write block for this query
            out_f.write(f"Query: {qi}\n")
            for rank, nid in enumerate(approx_ids, start=1):
                out_f.write(f"Nearest neighbor-{rank}: {int(nid)}\n")
                if rank <= len(approx_dists):
                    out_f.write(f"distanceApproximate: {float(approx_dists[rank-1]):.6f}\n")
                if rank <= len(true_dists):
                    out_f.write(f"distanceTrue: {float(true_dists[rank-1]):.6f}\n")
            out_f.write("R-near neighbors:\n")
            for nid in approx_R_ids:
                out_f.write(f"{int(nid)}\n")
            out_f.write("\n")

            if (qi + 1) % 100 == 0 or qi == nq - 1:
                print(f"[search] processed {qi + 1}/{nq} queries")

        # global metrics (use nq as total queries)
        if nq > 0:
            avg_AF = sum_AF / nq
            avg_recall_N = sum_recall_N / nq
            avg_t_approx = sum_t_approx / nq
            avg_t_true = sum_t_true / nq
            qps = nq / sum_t_approx if sum_t_approx > 0 else 0.0

            out_f.write(f"Average AF: {avg_AF:.6f}\n")
            out_f.write(f"Recall@N: {avg_recall_N:.6f}\n")
            out_f.write(f"QPS: {qps:.2f}\n")
            out_f.write(f"tApproximateAverage: {avg_t_approx:.6f}\n")
            out_f.write(f"tTrueAverage: {avg_t_true:.6f}\n")

            print(f"Average AF: {avg_AF:.6f}")
            print(f"Recall@N: {avg_recall_N:.6f}")
            print(f"QPS: {qps:.2f}")
            print(f"tApproximateAverage: {avg_t_approx:.6f}")
            print(f"tTrueAverage: {avg_t_true:.6f}")

    if count_R > 0:
        print(f"Recall@R: {sum_recall_R / count_R:.6f}")

    print("[search] done.")



if __name__ == "__main__":
    main()
