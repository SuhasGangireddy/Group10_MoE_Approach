# from mpi4py import MPI
# import torch
# import config


# def get_distributed_predictions(expert_model, task_id, digits, xb, comm, device):
#     """
#     Compute expert predictions in a distributed way.

#     - Each rank belongs to a task group (task_id) that shares the same
#       digit subset and expert architecture.
#     - Within each task group we average the logits across all replicas.
#     - On world rank 0 we then assemble a full NUM_CLASSES-sized logit
#       vector by placing each task's averaged subset logits into the
#       appropriate digit positions.

#     Returns:
#         - On world rank 0: tensor of shape [B, NUM_CLASSES]
#         - On all other ranks: None
#     """
#     world = comm
#     world_rank = world.Get_rank()

#     # Create a sub-communicator for this task
#     task_comm = world.Split(color=task_id, key=world_rank)
#     task_rank = task_comm.Get_rank()

#     # Run local expert forward pass on this batch
#     xb = xb.to(device)
#     expert_model.eval()
#     with torch.no_grad():
#         local_logits = expert_model(xb).cpu()  # [B, len(digits)]

#     # Gather logits from all replicas of this task and average on task root
#     gathered = task_comm.gather(local_logits, root=0)  # list of [B, len(digits)]
#     subset_logits = None
#     if task_rank == 0:
#         stacked = torch.stack(gathered, dim=0)         # [num_replicas, B, len(digits)]
#         subset_logits = stacked.mean(dim=0)            # [B, len(digits)]

#     # Now gather per-task subset logits to world rank 0
#     payload = (task_id, digits, subset_logits) if task_rank == 0 else None
#     all_payloads = world.gather(payload, root=0)

#     if world_rank != 0:
#         return None

#     # On world rank 0: assemble global NUM_CLASSES logits
#     B = xb.size(0)

#     # Determine dtype from the first non-None payload
#     tensor_dtype = None
#     for item in all_payloads:
#         if item is not None:
#             tensor_dtype = item[2].dtype
#             break
#     if tensor_dtype is None:
#         # No experts? Fallback to float32 (should not normally happen)
#         tensor_dtype = torch.float32

#     global_logits = torch.full(
#         (B, config.NUM_CLASSES),
#         config.MASK_VALUE,
#         dtype=tensor_dtype,
#     )

#     for item in all_payloads:
#         if item is None:
#             continue
#         _, task_digits, task_logits = item  # task_logits: [B, len(task_digits)]
#         for idx, d in enumerate(task_digits):
#             global_logits[:, d] = task_logits[:, idx]

#     return global_logits

from mpi4py import MPI
import torch
import config


def get_distributed_predictions(expert_model, task_id, digits, xb, comm, device):
    """Compute expert predictions in a distributed way and return
    per-task global logits suitable for gating.

    Each rank belongs to a task group (task_id) that shares the same
    digit subset and expert architecture. Within each task group we
    average the logits across all replicas. On world rank 0 we then
    construct a tensor of shape [B, NUM_TASKS, NUM_CLASSES] where, for
    each task, only its digit subset positions are filled and other
    positions are masked with MASK_VALUE.

    Args:
        expert_model: local expert model on this rank
        task_id: integer in [0, NUM_TASKS-1]
        digits: list of digit indices for this task
        xb: input batch tensor [B, 1, 28, 28]
        comm: global MPI communicator
        device: torch.device

    Returns:
        On world rank 0: tensor [B, NUM_TASKS, NUM_CLASSES]
        On all other ranks: None
    """
    world = comm
    world_rank = world.Get_rank()

    # Split communicator so that all ranks with the same task_id form a group
    task_comm = world.Split(color=task_id, key=world_rank)
    task_rank = task_comm.Get_rank()

    xb = xb.to(device)

    expert_model.eval()
    with torch.no_grad():
        local_logits = expert_model(xb).cpu()  # [B, len(digits)]

    # Gather logits from replicas of this task and average on the task root
    gathered = task_comm.gather(local_logits, root=0)  # list of [B, len(digits)]
    subset_logits = None
    if task_rank == 0:
        stacked = torch.stack(gathered, dim=0)         # [num_replicas, B, len(digits)]
        subset_logits = stacked.mean(dim=0)            # [B, len(digits)]

    # Now gather per-task subset logits to world rank 0
    payload = (task_id, digits, subset_logits) if task_rank == 0 else None
    all_payloads = world.gather(payload, root=0)

    if world_rank != 0:
        return None

    # On world rank 0: assemble tensor [B, NUM_TASKS, NUM_CLASSES]
    B = xb.size(0)
    T = config.NUM_TASKS
    C = config.NUM_CLASSES

    # Determine dtype from the first non-None payload
    tensor_dtype = None
    for item in all_payloads:
        if item is not None:
            tensor_dtype = item[2].dtype
            break
    if tensor_dtype is None:
        tensor_dtype = torch.float32

    # task_logits[t, b, c] is the logit for class c from task t for sample b.
    task_logits = torch.full(
        (T, B, C),
        config.MASK_VALUE,
        dtype=tensor_dtype,
    )

    for item in all_payloads:
        if item is None:
            continue
        t_id, task_digits, task_subset_logits = item  # [B, len(task_digits)]
        for idx, d in enumerate(task_digits):
            if 0 <= d < C:
                task_logits[t_id, :, d] = task_subset_logits[:, idx]

    # Return as [B, T, C]
    return task_logits.permute(1, 0, 2)