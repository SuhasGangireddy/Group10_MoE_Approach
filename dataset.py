import os
import gzip
import struct
import numpy as np
import torch
from torch.utils.data import TensorDataset
import config


# ---------------------------------------------------------
# Read IDX binary or GZIP IDX file
# ---------------------------------------------------------
def read_idx(filepath):
    # Choose proper open method (raw or gzip)
    open_fn = gzip.open if filepath.endswith(".gz") else open

    with open_fn(filepath, "rb") as f:
        # Read magic number
        magic, = struct.unpack(">I", f.read(4))

        # --------------------------
        #   Images file (2051)
        # --------------------------
        if magic == 2051:
            num_images, rows, cols = struct.unpack(">III", f.read(12))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(num_images, 1, rows, cols)

        # --------------------------
        #   Labels file (2049)
        # --------------------------
        elif magic == 2049:
            num_items, = struct.unpack(">I", f.read(4))
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(num_items)

        else:
            raise ValueError(f"Invalid IDX magic number in {filepath}: {magic}")


# ---------------------------------------------------------
# Load MNIST (train, val, test)
# ---------------------------------------------------------
def load_mnist_from_idx():
    # GZIP paths expected
    train_images_path = os.path.join(config.DATA_DIR, "train-images-idx3-ubyte.gz")
    train_labels_path = os.path.join(config.DATA_DIR, "train-labels-idx1-ubyte.gz")
    test_images_path  = os.path.join(config.DATA_DIR, "t10k-images-idx3-ubyte.gz")
    test_labels_path  = os.path.join(config.DATA_DIR, "t10k-labels-idx1-ubyte.gz")

    # Load from IDX/GZIP IDX files
    X_train = read_idx(train_images_path)
    y_train = read_idx(train_labels_path)
    X_test  = read_idx(test_images_path)
    y_test  = read_idx(test_labels_path)

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32) / 255.0
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test  = torch.tensor(X_test, dtype=torch.float32) / 255.0
    y_test  = torch.tensor(y_test, dtype=torch.long)

    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------
# Filter dataset for specific expert (digits subset)
# ---------------------------------------------------------
class FilteredMNIST(TensorDataset):
    def __init__(self, X, Y, allowed_digits):
        mask = torch.zeros_like(Y, dtype=torch.bool)
        for d in allowed_digits:
            mask |= (Y == d)
        super().__init__(X[mask], Y[mask])


# ---------------------------------------------------------
# Provide train/val/test datasets for MPI workers
# ---------------------------------------------------------
def get_mnist_datasets(rank):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD

    # Only rank 0 loads MNIST from disk
    if rank == 0:
        Xtr, Ytr, Xte, Yte = load_mnist_from_idx()
    else:
        Xtr = Ytr = Xte = Yte = None

    # Broadcast full MNIST to all ranks
    Xtr = comm.bcast(Xtr, root=0)
    Ytr = comm.bcast(Ytr, root=0)
    Xte = comm.bcast(Xte, root=0)
    Yte = comm.bcast(Yte, root=0)

    # Train/validation split
    n = len(Xtr)
    split = int(0.9 * n)

    train_ds = TensorDataset(Xtr[:split], Ytr[:split])
    val_ds   = TensorDataset(Xtr[split:], Ytr[split:])
    test_ds  = TensorDataset(Xte, Yte)

    return train_ds, val_ds, test_ds
