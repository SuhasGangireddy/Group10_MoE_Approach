import csv
import os
import config

def append_metrics(name, epoch, tr_loss, tr_acc, va_loss, va_acc):
    if name == "baseline":
        file = config.BASELINE_LOG
    elif name == "manager":
        file = config.MANAGER_LOG
    else:
        rank = name.split("_")[1]
        file = config.EXPERT_LOG_FORMAT.format(rank)

    write_header = not os.path.exists(file)

    with open(file, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerow([epoch, tr_loss, tr_acc, va_loss, va_acc])
