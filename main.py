# ===========================
#          main.py
# ===========================
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F 
from mpi4py import MPI

import config
from dataset import get_mnist_datasets, FilteredMNIST
from distributed_ops import get_distributed_predictions
from models import BaselineCNN, ExpertCNN, ManagerNet
from logger import append_metrics

# -----------------------------------------------------------
#   Utility functions for analysis / reporting
# -----------------------------------------------------------

def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model, bytes_per_param=4):
    """Approx model size in MB assuming float32 params."""
    return count_parameters(model) * bytes_per_param / (1024 ** 2)


def print_model_stats(name, model):
    """Print parameter count and approximate size."""
    n_params = count_parameters(model)
    size_mb = model_size_mb(model)
    print(f"[{name}] Params: {n_params:,} (~{size_mb:.2f} MB)")

# -----------------------------------------------------------
#   Utility: Compute accuracy/loss on full 10-class baseline
# -----------------------------------------------------------
# def evaluate_baseline(model, loader, loss_fn, device):
#     model.eval()
#     total_loss, correct, total = 0, 0, 0
#     with torch.no_grad():
#         for xb, yb in loader:
#             xb, yb = xb.to(device), yb.to(device)
#             out = model(xb)
#             loss = loss_fn(out, yb)
#             total_loss += loss.item()
#             pred = out.argmax(1)
#             correct += (pred == yb).sum().item()
#             total += yb.size(0)
#     return total_loss / len(loader), 100 * correct / total

def evaluate_baseline(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    correct, total = 0, 0

    eval_start = time.time()

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)

            loss_sum += loss.item()
            preds = out.argmax(1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    elapsed = time.time() - eval_start
    avg_loss = loss_sum / len(loader)
    acc = 100.0 * correct / total

    # Generic eval timing print (used for val + test)
    print(
        f"[Baseline] Eval on {total} samples | "
        f"Loss={avg_loss:.4f} Acc={acc:6.2f}% | "
        f"Time={elapsed:.2f}s ({total / max(elapsed, 1e-6):.1f} img/s)"
    )

    return avg_loss, acc

# -----------------------------------------------------------
#   Baseline training (rank 0 only)
# -----------------------------------------------------------
# def train_baseline(train_ds, val_ds, device, rank):
#     if rank != 0:
#         return None

#     print("\n========== BASELINE TRAINING STARTED ==========\n")

#     model = BaselineCNN().to(device)
#     loss_fn = nn.CrossEntropyLoss()
#     opt = optim.Adam(model.parameters(), lr=config.LR_BASELINE)

#     tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
#     vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

#     t0 = time.time()

#     for epoch in range(1, config.EPOCHS_BASELINE + 1):
#         model.train()
#         tr_loss, correct, total = 0, 0, 0

#         for xb, yb in tl:
#             xb, yb = xb.to(device), yb.to(device)
#             opt.zero_grad()
#             out = model(xb)
#             loss = loss_fn(out, yb)
#             loss.backward()
#             opt.step()

#             tr_loss += loss.item()
#             pred = out.argmax(1)
#             correct += (pred == yb).sum().item()
#             total += yb.size(0)

#         train_loss = tr_loss / len(tl)
#         train_acc = 100 * correct / total
#         val_loss, val_acc = evaluate_baseline(model, vl, loss_fn, device)

#         append_metrics("baseline", epoch, train_loss, train_acc, val_loss, val_acc)

#         print(f"[Baseline] Epoch {epoch:2d} | "
#               f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
#               f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}%")

#     print(f"\n[Baseline] Training completed in {time.time() - t0:.2f} sec\n")
#     return model

# -----------------------------------------------------------
#   Baseline (single CNN) training
# -----------------------------------------------------------
def train_baseline(train_ds, val_ds, device, rank):
    # Only rank 0 actually trains the baseline
    if rank != 0:
        return None

    print("\n========== BASELINE TRAINING ==========\n")

    model = BaselineCNN(num_classes=config.NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=config.LR_BASELINE)

    tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

    train_start = time.time()

    for epoch in range(1, config.EPOCHS_BASELINE + 1):
        epoch_start = time.time()

        model.train()
        tr_loss_sum = 0.0
        tr_correct, tr_total = 0, 0

        for xb, yb in tl:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()

            tr_loss_sum += loss.item()
            preds = out.argmax(1)
            tr_correct += (preds == yb).sum().item()
            tr_total += yb.size(0)

        train_loss = tr_loss_sum / len(tl)
        train_acc = 100.0 * tr_correct / tr_total

        # Validation
        val_loss, val_acc = evaluate_baseline(model, vl, loss_fn, device)

        append_metrics("baseline", epoch, train_loss, train_acc, val_loss, val_acc)

        epoch_time = time.time() - epoch_start
        print(
            f"[Baseline] Epoch {epoch:2d} | "
            f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
            f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}% | "
            f"Time={epoch_time:.2f}s"
        )

    total_time = time.time() - train_start
    print(f"\n[Baseline] Total training time: {total_time:.2f} sec\n")

    # Save model + print stats
    save_path = os.path.join(config.MODEL_DIR, "baseline_cnn.pt")
    torch.save(model.state_dict(), save_path)
    print(f"[Baseline] Saved model to {save_path}")
    print_model_stats("Baseline", model)

    return model


# -----------------------------------------------------------
#   Expert training with correct label remapping
# -----------------------------------------------------------
# def train_expert(train_ds, val_ds, digits, rank, device):
#     Xtr, Ytr = train_ds.tensors
#     Xva, Yva = val_ds.tensors

#     tr = FilteredMNIST(Xtr, Ytr, digits)
#     va = FilteredMNIST(Xva, Yva, digits)

#     model = ExpertCNN(num_classes=len(digits)).to(device)
#     loss_fn = nn.CrossEntropyLoss()
#     opt = optim.Adam(model.parameters(), lr=config.LR_EXPERT)

#     tl = DataLoader(tr, batch_size=config.BATCH_SIZE, shuffle=True)
#     vl = DataLoader(va, batch_size=config.BATCH_SIZE)

#     print(f"[Rank {rank}] Expert digits={digits} | TrainSamples={len(tr)}")

#     t0 = time.time()

#     for epoch in range(1, config.EPOCHS_EXPERT + 1):
#         model.train()
#         tr_loss, correct, total = 0, 0, 0

#         for xb, yb in tl:
#             xb = xb.to(device)

#             # Remap labels to local expert space
#             local_y = torch.zeros_like(yb)
#             for idx, d in enumerate(digits):
#                 local_y[yb == d] = idx
#             local_y = local_y.to(device)

#             opt.zero_grad()
#             out = model(xb)
#             loss = loss_fn(out, local_y)
#             loss.backward()
#             opt.step()

#             tr_loss += loss.item()
#             pred = out.argmax(1)
#             correct += (pred == local_y).sum().item()
#             total += yb.size(0)

#         train_loss = tr_loss / len(tl)
#         train_acc = 100 * correct / total

#         # Validation
#         val_loss_sum, val_correct, val_total = 0, 0, 0
#         model.eval()
#         with torch.no_grad():
#             for xb, yb in vl:
#                 xb = xb.to(device)
#                 local_y = torch.zeros_like(yb)
#                 for idx, d in enumerate(digits):
#                     local_y[yb == d] = idx
#                 local_y = local_y.to(device)

#                 out = model(xb)
#                 vloss = loss_fn(out, local_y)

#                 val_loss_sum += vloss.item()
#                 pred = out.argmax(1)
#                 val_correct += (pred == local_y).sum().item()
#                 val_total += yb.size(0)

#         val_loss = val_loss_sum / len(vl)
#         val_acc = 100 * val_correct / val_total

#         append_metrics(f"expert_{rank}", epoch, train_loss, train_acc, val_loss, val_acc)

#         print(f"[Rank {rank}] Expert Epoch {epoch:2d} | "
#               f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
#               f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}%")

#     print(f"[Rank {rank}] Expert training time: {time.time() - t0:.2f} sec\n")
#     return model

# -----------------------------------------------------------
#   Expert training (per rank / per task)
# -----------------------------------------------------------
def train_expert(train_ds, val_ds, digits, rank, device):
    """
    Train one expert on its subset of digits.

    This function is called on every rank, with `digits` selecting
    which labels this expert specializes on.
    """
    print(f"\n========== EXPERT TRAINING (rank {rank}, digits={digits}) ==========\n")

    Xtr, Ytr = train_ds.tensors
    Xva, Yva = val_ds.tensors

    tr = FilteredMNIST(Xtr, Ytr, digits)
    va = FilteredMNIST(Xva, Yva, digits)

    model = ExpertCNN(num_classes=len(digits)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=config.LR_EXPERT)

    tl = DataLoader(tr, batch_size=config.BATCH_SIZE, shuffle=True)
    vl = DataLoader(va, batch_size=config.BATCH_SIZE)

    train_start = time.time()

    for epoch in range(1, config.EPOCHS_EXPERT + 1):
        epoch_start = time.time()

        model.train()
        tr_loss_sum = 0.0
        tr_correct, tr_total = 0, 0

        for xb, yb in tl:
            xb = xb.to(device)

            # Remap labels to local expert space [0 .. len(digits)-1]
            local_y = torch.zeros_like(yb)
            for idx, d in enumerate(digits):
                local_y[yb == d] = idx
            local_y = local_y.to(device)

            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, local_y)
            loss.backward()
            opt.step()

            tr_loss_sum += loss.item()
            preds = out.argmax(1)
            tr_correct += (preds == local_y).sum().item()
            tr_total += local_y.size(0)

        train_loss = tr_loss_sum / len(tl)
        train_acc = 100.0 * tr_correct / tr_total

        # Validation in local label space
        model.eval()
        v_loss_sum = 0.0
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for xb, yb in vl:
                xb = xb.to(device)
                local_y = torch.zeros_like(yb)
                for idx, d in enumerate(digits):
                    local_y[yb == d] = idx
                local_y = local_y.to(device)

                out = model(xb)
                loss = loss_fn(out, local_y)

                v_loss_sum += loss.item()
                preds = out.argmax(1)
                v_correct += (preds == local_y).sum().item()
                v_total += local_y.size(0)

        val_loss = v_loss_sum / len(vl)
        val_acc = 100.0 * v_correct / v_total

        append_metrics(f"expert_{rank}", epoch, train_loss, train_acc, val_loss, val_acc)

        epoch_time = time.time() - epoch_start
        print(
            f"[Expert {rank}] Epoch {epoch:2d} | "
            f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
            f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}% | "
            f"Time={epoch_time:.2f}s"
        )

    total_time = time.time() - train_start
    print(f"[Expert {rank}] Total training time: {total_time:.2f} sec")

    # Save this expert and report stats
    task_id = rank % config.NUM_TASKS
    save_path = os.path.join(config.MODEL_DIR, f"expert_rank{rank}_task{task_id}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"[Expert {rank}] Saved model to {save_path}")
    print_model_stats(f"Expert rank {rank}", model)

    return model

# -----------------------------------------------------------
#   Manager Training
# -----------------------------------------------------------
# def train_manager(train_ds, val_ds, expert_model, digits, comm, device):
#     """
#     Train the Manager network on rank 0 while using all ranks to
#     compute distributed expert predictions.
#     """
#     rank = comm.Get_rank()
#     task_id = rank % config.NUM_TASKS

#     if rank == 0:
#         print("\n========== MANAGER TRAINING STARTED ==========\n")
#         manager = ManagerNet().to(device)
#         loss_fn = nn.CrossEntropyLoss()
#         opt = optim.Adam(manager.parameters(), lr=config.LR_MANAGER)
#     else:
#         manager = None
#         loss_fn = nn.CrossEntropyLoss()  # only used on rank 0
#         opt = None

#     tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
#     vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

#     t0 = time.time()

#     for epoch in range(1, config.EPOCHS_MANAGER + 1):
#         if rank == 0:
#             print(f"[Manager] Epoch {epoch}")

#         # ---------------------------
#         # Training
#         # ---------------------------
#         tr_loss_sum = 0.0
#         tr_correct, tr_total = 0, 0

#         for xb, yb in tl:
#             # Broadcast the batch from rank 0 to all ranks
#             xb = comm.bcast(xb if rank == 0 else None, root=0)
#             yb = comm.bcast(yb if rank == 0 else None, root=0)

#             # All ranks collaborate to compute expert predictions
#             g_logits = get_distributed_predictions(
#                 expert_model, task_id, digits, xb, comm, device
#             )

#             if rank != 0:
#                 continue  # non-root ranks only help with expert computation

#             opt.zero_grad()
#             out = manager(g_logits.to(device))
#             loss = loss_fn(out, yb.to(device))
#             loss.backward()
#             opt.step()

#             tr_loss_sum += loss.item()
#             preds = out.argmax(1)
#             tr_correct += (preds == yb.to(device)).sum().item()
#             tr_total += yb.size(0)

#         if rank == 0:
#             train_loss = tr_loss_sum / len(tl)
#             train_acc = 100.0 * tr_correct / tr_total
#         else:
#             train_loss = None
#             train_acc = None

#         # ---------------------------
#         # Validation
#         # ---------------------------
#         v_loss_sum = 0.0
#         v_correct, v_total = 0, 0

#         for xb, yb in vl:
#             xb = comm.bcast(xb if rank == 0 else None, root=0)
#             yb = comm.bcast(yb if rank == 0 else None, root=0)

#             g_logits = get_distributed_predictions(
#                 expert_model, task_id, digits, xb, comm, device
#             )

#             if rank != 0:
#                 continue

#             with torch.no_grad():
#                 out = manager(g_logits.to(device))
#                 loss = loss_fn(out, yb.to(device))

#             v_loss_sum += loss.item()
#             preds = out.argmax(1)
#             v_correct += (preds == yb.to(device)).sum().item()
#             v_total += yb.size(0)

#         if rank == 0:
#             val_loss = v_loss_sum / len(vl)
#             val_acc = 100.0 * v_correct / v_total

#             append_metrics("manager", epoch, train_loss, train_acc, val_loss, val_acc)

#             print(
#                 f"[Manager] Epoch {epoch:2d} | "
#                 f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
#                 f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}%"
#             )

#         # Ensure all ranks stay in sync between epochs
#         comm.Barrier()

#     if rank == 0:
#         print(f"\n[Manager] Training completed in {time.time() - t0:.2f} sec\n")

#     return manager

# -----------------------------------------------------------
#   Manager Training (image-based routing, PROBABILISTIC MIX)
# -----------------------------------------------------------
# def train_manager(train_ds, val_ds, expert_model, digits, comm, device):
#     """Train the Manager (image-based router) on rank 0 while using all
#     ranks to compute distributed expert predictions.

#     The Manager sees only the input image and produces, for each sample,
#     a distribution over tasks. Those gates are then used to combine
#     per-task expert *probabilities* into a single global distribution.
#     """
#     rank = comm.Get_rank()
#     task_id = rank % config.NUM_TASKS

#     if rank == 0:
#         print("\n========== MANAGER (IMAGE-BASED ROUTER) TRAINING ==========\n")
#         manager = ManagerNet().to(device)
#         loss_fn = nn.NLLLoss()   # expects log probabilities
#         opt = optim.Adam(manager.parameters(), lr=config.LR_MANAGER)
#     else:
#         manager = None
#         loss_fn = nn.NLLLoss()
#         opt = None

#     tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
#     vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

#     t0 = time.time()

#     for epoch in range(1, config.EPOCHS_MANAGER + 1):
#         if rank == 0:
#             print(f"[Manager] Epoch {epoch}")

#         # ---------------------------
#         # Training
#         # ---------------------------
#         tr_loss_sum = 0.0
#         tr_correct, tr_total = 0, 0

#         for xb, yb in tl:
#             # Broadcast batch from rank 0 to all ranks
#             xb = comm.bcast(xb if rank == 0 else None, root=0)
#             yb = comm.bcast(yb if rank == 0 else None, root=0)

#             # All ranks compute expert predictions
#             task_logits = get_distributed_predictions(
#                 expert_model, task_id, digits, xb, comm, device
#             )
#             # task_logits: [B, NUM_TASKS, NUM_CLASSES] on rank 0; None elsewhere

#             if rank != 0:
#                 continue  # non-root ranks only help with expert computation

#             xb_dev = xb.to(device)
#             yb_dev = yb.to(device)
#             task_logits_dev = task_logits.to(device)  # [B, T, C]

#             # ---- Image-based routing on rank 0 ----
#             gate_logits = manager(xb_dev)                 # [B, NUM_TASKS]
#             gate_weights = F.softmax(gate_logits, dim=1)  # [B, NUM_TASKS]

#             # Convert each task's logits to probabilities over classes
#             # shape: [B, T, C]
#             per_task_probs = F.softmax(task_logits_dev, dim=2)

#             # Mix probabilities with gates: [B, C]
#             combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

#             # Convert to log-probabilities for NLLLoss
#             eps = 1e-12
#             log_probs = torch.log(combined_probs + eps)   # [B, C]

#             opt.zero_grad()
#             loss = loss_fn(log_probs, yb_dev)
#             loss.backward()
#             opt.step()

#             tr_loss_sum += loss.item()
#             preds = log_probs.argmax(1)
#             tr_correct += (preds == yb_dev).sum().item()
#             tr_total += yb_dev.size(0)

#         if rank == 0:
#             train_loss = tr_loss_sum / len(tl)
#             train_acc = 100.0 * tr_correct / tr_total
#         else:
#             train_loss = None
#             train_acc = None

#         # ---------------------------
#         # Validation
#         # ---------------------------
#         v_loss_sum = 0.0
#         v_correct, v_total = 0, 0

#         for xb, yb in vl:
#             xb = comm.bcast(xb if rank == 0 else None, root=0)
#             yb = comm.bcast(yb if rank == 0 else None, root=0)

#             task_logits = get_distributed_predictions(
#                 expert_model, task_id, digits, xb, comm, device
#             )

#             if rank != 0:
#                 continue

#             with torch.no_grad():
#                 xb_dev = xb.to(device)
#                 yb_dev = yb.to(device)
#                 task_logits_dev = task_logits.to(device)

#                 gate_logits = manager(xb_dev)                 # [B, T]
#                 gate_weights = F.softmax(gate_logits, dim=1)  # [B, T]

#                 per_task_probs = F.softmax(task_logits_dev, dim=2)  # [B, T, C]
#                 combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

#                 eps = 1e-12
#                 log_probs = torch.log(combined_probs + eps)

#                 loss = loss_fn(log_probs, yb_dev)

#             v_loss_sum += loss.item()
#             preds = log_probs.argmax(1)
#             v_correct += (preds == yb_dev).sum().item()
#             v_total += yb_dev.size(0)

#         if rank == 0:
#             val_loss = v_loss_sum / len(vl)
#             val_acc = 100.0 * v_correct / v_total

#             append_metrics("manager", epoch, train_loss, train_acc, val_loss, val_acc)

#             print(
#                 f"[Manager] Epoch {epoch:2d} | "
#                 f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
#                 f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}%"
#             )

#         comm.Barrier()

#     if rank == 0:
#         print(f"\n[Manager] Training completed in {time.time() - t0:.2f} sec\n")

#     return manager

# -----------------------------------------------------------
#   Manager Training (image-based routing, PROBABILISTIC MIX)
# -----------------------------------------------------------
def train_manager(train_ds, val_ds, expert_model, digits, comm, device):
    """Train the Manager (image-based router) on rank 0 while using all
    ranks to compute distributed expert predictions.
    """
    rank = comm.Get_rank()
    task_id = rank % config.NUM_TASKS

    if rank == 0:
        print("\n========== MANAGER (IMAGE-BASED ROUTER) TRAINING ==========\n")
        manager = ManagerNet().to(device)
        loss_fn = nn.NLLLoss()   # expects log probabilities
        opt = optim.Adam(manager.parameters(), lr=config.LR_MANAGER)
    else:
        manager = None
        loss_fn = nn.NLLLoss()
        opt = None

    tl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    vl = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

    train_start = time.time()

    for epoch in range(1, config.EPOCHS_MANAGER + 1):
        if rank == 0:
            print(f"[Manager] Epoch {epoch}")

        # ---------------------------
        # Training
        # ---------------------------
        epoch_start = time.time()
        tr_loss_sum = 0.0
        tr_correct, tr_total = 0, 0

        for xb, yb in tl:
            xb = comm.bcast(xb if rank == 0 else None, root=0)
            yb = comm.bcast(yb if rank == 0 else None, root=0)

            task_logits = get_distributed_predictions(
                expert_model, task_id, digits, xb, comm, device
            )  # [B, T, C] on rank 0

            if rank != 0:
                continue

            xb_dev = xb.to(device)
            yb_dev = yb.to(device)
            task_logits_dev = task_logits.to(device)

            gate_logits = manager(xb_dev)                 # [B, T]
            gate_weights = F.softmax(gate_logits, dim=1)  # [B, T]

            per_task_probs = F.softmax(task_logits_dev, dim=2)  # [B, T, C]
            combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

            eps = 1e-12
            log_probs = torch.log(combined_probs + eps)   # [B, C]

            opt.zero_grad()
            loss = loss_fn(log_probs, yb_dev)
            loss.backward()
            opt.step()

            tr_loss_sum += loss.item()
            preds = log_probs.argmax(1)
            tr_correct += (preds == yb_dev).sum().item()
            tr_total += yb_dev.size(0)

        if rank == 0:
            train_loss = tr_loss_sum / len(tl)
            train_acc = 100.0 * tr_correct / tr_total
        else:
            train_loss = None
            train_acc = None

        # ---------------------------
        # Validation
        # ---------------------------
        v_loss_sum = 0.0
        v_correct, v_total = 0, 0

        for xb, yb in vl:
            xb = comm.bcast(xb if rank == 0 else None, root=0)
            yb = comm.bcast(yb if rank == 0 else None, root=0)

            task_logits = get_distributed_predictions(
                expert_model, task_id, digits, xb, comm, device
            )

            if rank != 0:
                continue

            with torch.no_grad():
                xb_dev = xb.to(device)
                yb_dev = yb.to(device)
                task_logits_dev = task_logits.to(device)

                gate_logits = manager(xb_dev)
                gate_weights = F.softmax(gate_logits, dim=1)
                per_task_probs = F.softmax(task_logits_dev, dim=2)
                combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

                eps = 1e-12
                log_probs = torch.log(combined_probs + eps)

                loss = loss_fn(log_probs, yb_dev)

            v_loss_sum += loss.item()
            preds = log_probs.argmax(1)
            v_correct += (preds == yb_dev).sum().item()
            v_total += yb_dev.size(0)

        if rank == 0:
            val_loss = v_loss_sum / len(vl)
            val_acc = 100.0 * v_correct / v_total

            append_metrics("manager", epoch, train_loss, train_acc, val_loss, val_acc)

            epoch_time = time.time() - epoch_start
            print(
                f"[Manager] Epoch {epoch:2d} | "
                f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:6.2f}% | "
                f"ValLoss={val_loss:.4f} ValAcc={val_acc:6.2f}% | "
                f"Time={epoch_time:.2f}s"
            )

        comm.Barrier()

    if rank == 0:
        total_time = time.time() - train_start
        print(f"\n[Manager] Training completed in {total_time:.2f} sec\n")

        # Save manager & stats
        save_path = os.path.join(config.MODEL_DIR, "manager_router.pt")
        torch.save(manager.state_dict(), save_path)
        print(f"[Manager] Saved model to {save_path}")
        print_model_stats("Manager (router)", manager)

    return manager

# -----------------------------------------------------------
#   Final distributed evaluation
# -----------------------------------------------------------
# def final_distributed_eval(test_ds, expert_model, digits, manager_model, comm, device):
#     """
#     Run final evaluation using distributed experts and a single Manager
#     living on rank 0.

#     All ranks participate in the MPI collectives; only rank 0 computes
#     accuracy and prints the results.
#     """
#     rank = comm.Get_rank()
#     task_id = rank % config.NUM_TASKS

#     loader = DataLoader(test_ds, batch_size=1000)
#     correct, total = 0, 0

#     if rank == 0:
#         print("\n========== FINAL DISTRIBUTED EVALUATION ==========\n")
#         t0 = time.time()
#     else:
#         t0 = None  # unused

#     for xb, yb in loader:
#         # Broadcast the batch from rank 0 so every rank has the same data
#         xb = comm.bcast(xb if rank == 0 else None, root=0)
#         yb = comm.bcast(yb if rank == 0 else None, root=0)

#         # All ranks compute expert predictions; rank 0 receives global logits
#         g_logits = get_distributed_predictions(
#             expert_model, task_id, digits, xb, comm, device
#         )

#         if rank != 0:
#             continue

#         with torch.no_grad():
#             out = manager_model(g_logits.to(device))
#             preds = out.argmax(1)

#         correct += (preds == yb.to(device)).sum().item()
#         total += yb.size(0)

#     if rank == 0:
#         acc = 100.0 * correct / total
#         print(f"[Distributed] Final Accuracy: {acc:.2f}%")
#         print(f"[Distributed] Evaluation time: {time.time() - t0:.2f} sec\n")

# -----------------------------------------------------------
#   Final distributed evaluation (image-based routing, PROB MIX)
# -----------------------------------------------------------
# def final_distributed_eval(test_ds, expert_model, digits, manager_model, comm, device):
#     """Run final evaluation using distributed experts and a single
#     image-based Manager (router) living on rank 0.

#     All ranks participate in MPI collectives; only rank 0 computes
#     accuracy and prints the results.
#     """
#     rank = comm.Get_rank()
#     task_id = rank % config.NUM_TASKS

#     loader = DataLoader(test_ds, batch_size=1000)
#     correct, total = 0, 0

#     if rank == 0:
#         print("\n========== FINAL DISTRIBUTED EVAL (IMAGE-ROUTED) ==========\n")
#         t0 = time.time()
#     else:
#         t0 = None

#     for xb, yb in loader:
#         xb = comm.bcast(xb if rank == 0 else None, root=0)
#         yb = comm.bcast(yb if rank == 0 else None, root=0)

#         task_logits = get_distributed_predictions(
#             expert_model, task_id, digits, xb, comm, device
#         )

#         if rank != 0:
#             continue

#         with torch.no_grad():
#             xb_dev = xb.to(device)
#             yb_dev = yb.to(device)
#             task_logits_dev = task_logits.to(device)  # [B, T, C]

#             gate_logits = manager_model(xb_dev)          # [B, T]
#             gate_weights = F.softmax(gate_logits, dim=1) # [B, T]

#             per_task_probs = F.softmax(task_logits_dev, dim=2)  # [B, T, C]
#             combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

#             preds = combined_probs.argmax(1)

#         correct += (preds == yb_dev).sum().item()
#         total += yb_dev.size(0)

#     if rank == 0:
#         acc = 100.0 * correct / total
#         print(f"[Distributed] Final Accuracy (image-routed): {acc:.2f}%")
#         print(f"[Distributed] Evaluation time: {time.time() - t0:.2f} sec\n")

# -----------------------------------------------------------
#   Final distributed evaluation (image-based routing, PROB MIX)
# -----------------------------------------------------------
def final_distributed_eval(test_ds, expert_model, digits, manager_model, comm, device):
    """Run final evaluation using distributed experts and a single
    image-based Manager (router) living on rank 0.
    """
    rank = comm.Get_rank()
    task_id = rank % config.NUM_TASKS

    loader = DataLoader(test_ds, batch_size=1000)
    correct, total = 0, 0

    if rank == 0:
        print("\n========== FINAL DISTRIBUTED EVAL (IMAGE-ROUTED) ==========\n")
        eval_start = time.time()
    else:
        eval_start = None

    for xb, yb in loader:
        xb = comm.bcast(xb if rank == 0 else None, root=0)
        yb = comm.bcast(yb if rank == 0 else None, root=0)

        task_logits = get_distributed_predictions(
            expert_model, task_id, digits, xb, comm, device
        )

        if rank != 0:
            continue

        with torch.no_grad():
            xb_dev = xb.to(device)
            yb_dev = yb.to(device)
            task_logits_dev = task_logits.to(device)

            gate_logits = manager_model(xb_dev)           # [B, T]
            gate_weights = F.softmax(gate_logits, dim=1)  # [B, T]

            per_task_probs = F.softmax(task_logits_dev, dim=2)  # [B, T, C]
            combined_probs = (gate_weights.unsqueeze(2) * per_task_probs).sum(dim=1)

            preds = combined_probs.argmax(1)

        correct += (preds == yb_dev).sum().item()
        total += yb_dev.size(0)

    if rank == 0:
        elapsed = time.time() - eval_start
        acc = 100.0 * correct / total
        print(
            f"[Distributed] Final Accuracy (image-routed): {acc:.2f}% | "
            f"Time={elapsed:.2f}s ({total / max(elapsed, 1e-6):.1f} img/s)"
        )

def print_complexity_summary(baseline_model, expert_model, manager_model, comm):
    """Print a small summary of parameter counts and conceptual complexity."""
    rank = comm.Get_rank()
    if rank != 0:
        return

    print("\n========== COMPLEXITY & RESOURCE SUMMARY ==========\n")

    # Baseline stats
    print_model_stats("Baseline", baseline_model)

    # Expert stats (one exemplar)
    print_model_stats("Expert (single task expert)", expert_model)

    # Manager stats
    print_model_stats("Manager (image router)", manager_model)

    world = comm.Get_size()
    replicas_per_task = max(world // config.NUM_TASKS, 1)

    print(f"\n[Setup]")
    print(f"- World size             : {world} ranks")
    print(f"- Num tasks (experts)    : {config.NUM_TASKS}")
    print(f"- Replicas per task      : ~{replicas_per_task} (rank % NUM_TASKS)")

    # Conceptual discussion (printed, not changing code)
    print("\n[Complexity (high-level, per sample)]")
    print("- Baseline:")
    print("    O(C_baseline) = single CNN forward over all 10 classes on 1 device.")
    print("- MoE (Distributed):")
    print("    O(C_router)    = small CNN on image (manager).")
    print("    O(C_expert)    = subset-class CNN on each rank, in parallel.")
    print("    Per-node work  ~ O(C_expert) vs O(C_baseline) on a single node.")
    print("    Effective cost ~ max(C_expert, C_router) rather than sum across experts.")

    print("\n[Space / scaling intuition]")
    print("- Baseline memory: Θ(#params_baseline).")
    print("- MoE unique parameters: Θ(#params_expert * NUM_TASKS + #params_manager).")
    print("- Physical memory scales with world size due to replicas,")
    print("  but each device only holds ONE expert + (optionally) the small router.")
    print("  This is amenable to model-parallel scaling across many nodes.\n")

# -----------------------------------------------------------
#                   MAIN ENTRY
# -----------------------------------------------------------
# def main():
#     comm = MPI.COMM_WORLD
#     rank = comm.Get_rank()
#     size = comm.Get_size()
#     device = torch.device("cpu")

#     if rank == 0:
#         print("\n===============================================")
#         print(f"  Distributed Mixture-of-Experts (MPI)")
#         print(f"  Total MPI Ranks : {size}")
#         print(f"  Device          : CPU")
#         print(f"  Expert Tasks    : {config.NUM_TASKS} (replicated)")
#         print("===============================================\n")

#     train_ds, val_ds, test_ds = get_mnist_datasets(rank)
#     comm.Barrier()

#     # ---------------------------------------------------
#     # 1) Train baseline model on rank 0 for comparison
#     # ---------------------------------------------------
#     baseline_model = train_baseline(train_ds, val_ds, device, rank)

#     if rank == 0:
#         # Evaluate baseline on test set
#         test_loader = DataLoader(test_ds, batch_size=1000)
#         loss_fn = nn.CrossEntropyLoss()
#         test_loss, test_acc = evaluate_baseline(
#             baseline_model, test_loader, loss_fn, device
#         )
#         print(f"[Baseline] TestLoss={test_loss:.4f} TestAcc={test_acc:.2f}%\n")

#     # Sync all ranks before starting distributed training
#     comm.Barrier()

#     # ---------------------------------------------------
#     # 2) Distributed Mixture-of-Experts training
#     # ---------------------------------------------------
#     # Assign expert task by modulo mapping
#     task_id = rank % config.NUM_TASKS
#     digits = config.TASK_DEFINITIONS[task_id]

#     # Train Expert
#     expert_model = train_expert(train_ds, val_ds, digits, rank, device)
#     comm.Barrier()

#     # Train Manager
#     manager_model = train_manager(train_ds, val_ds, expert_model, digits, comm, device)
#     comm.Barrier()

#     # Final Eval
#     final_distributed_eval(test_ds, expert_model, digits, manager_model, comm, device)
#     comm.Barrier()

# -----------------------------------------------------------
#                   MAIN ENTRY
# -----------------------------------------------------------
def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    device = torch.device("cpu")

    if rank == 0:
        print("\n===============================================")
        print("  Distributed Mixture-of-Experts (MPI)")
        print(f"  Total MPI Ranks : {size}")
        print(f"  Device          : {device}")
        print(f"  Expert Tasks    : {config.NUM_TASKS} (replicated)")
        print("===============================================\n")

    # Load MNIST once and broadcast to all ranks inside get_mnist_datasets
    train_ds, val_ds, test_ds = get_mnist_datasets(rank)
    comm.Barrier()

    # ---------------------------------------------------
    # 1) Train baseline model on rank 0 for comparison
    # ---------------------------------------------------
    baseline_model = train_baseline(train_ds, val_ds, device, rank)

    if rank == 0:
        test_loader = DataLoader(test_ds, batch_size=1000)
        loss_fn = nn.CrossEntropyLoss()
        test_loss, test_acc = evaluate_baseline(
            baseline_model, test_loader, loss_fn, device
        )
        print(f"[Baseline] TestLoss={test_loss:.4f} TestAcc={test_acc:.2f}%\n")

    # Sync all ranks before starting distributed training
    comm.Barrier()

    # ---------------------------------------------------
    # 2) Distributed Mixture-of-Experts training (gated)
    # ---------------------------------------------------
    # Assign expert task by modulo mapping
    task_id = rank % config.NUM_TASKS
    digits = config.TASK_DEFINITIONS[task_id]

    # Train Expert for this task on each rank group
    expert_model = train_expert(train_ds, val_ds, digits, rank, device)
    comm.Barrier()

    # Train Manager (gating network)
    manager_model = train_manager(train_ds, val_ds, expert_model, digits, comm, device)
    comm.Barrier()

    # Final distributed evaluation (all ranks participate; rank 0 reports)
    final_distributed_eval(test_ds, expert_model, digits, manager_model, comm, device)
    comm.Barrier()

    # Print a summary of model sizes and conceptual complexity (rank 0 only)
    if rank == 0 and baseline_model is not None:
        print_complexity_summary(baseline_model, expert_model, manager_model, comm)

if __name__ == "__main__":
    main()