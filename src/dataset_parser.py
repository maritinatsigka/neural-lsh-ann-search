import numpy as np
import struct
import os

#LOAD MNIST DATASET
def _load_mnist(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n_images, rows, cols = struct.unpack(">IIII", f.read(16)) #header
        if magic != 2051:
            raise ValueError(f"Invalid MNIST magic number in {path}")

        data = np.frombuffer(f.read(), dtype=np.uint8)
        if data.size != n_images * rows * cols:
            raise ValueError("MNIST file size does not match header")

        data = data.reshape(n_images, rows * cols).astype(np.float32) #flatten
        return data

#LOAD SIFT DATASET
def _load_sift(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "rb") as f:
        raw = f.read()

    #first int = dim
    dim = struct.unpack_from("<i", raw, 0)[0]
    if dim <= 0 or dim > 10000:
        raise ValueError(f"Strange dim in fvecs file {path}: {dim}")

    #bytes per vector
    vec_size = 4 + dim * 4
    #how many vectors
    n_vectors = len(raw) // vec_size

    vectors = []
    offset = 0
    for _ in range(n_vectors):
        d = struct.unpack_from("<i", raw, offset)[0] #dim again
        offset += 4
        if d != dim:
            raise ValueError("Inconsistent dim inside fvecs file")

        vec = np.frombuffer(raw, dtype=np.float32, count=dim, offset=offset) #vector
        vectors.append(vec.copy())
        offset += dim * 4

    return np.vstack(vectors)

#API
def load_dataset(path: str, data_type: str) -> np.ndarray:
    data_type = data_type.lower()
    if data_type == "mnist":
        return _load_mnist(path)
    elif data_type == "sift":
        return _load_sift(path)
    else:
        raise ValueError(f"Unknown data_type '{data_type}'")

#Load queries
def load_queries(path: str, data_type: str) -> np.ndarray:
    return load_dataset(path, data_type)


if __name__ == "__main__":
    print("dataset_parser.py – run via nlsh_build.py or nlsh_search.py")
