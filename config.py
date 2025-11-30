import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join("data")
LOG_DIR = os.path.join("logs/r9")
OUTPUT_DIR = os.path.join("outputs")

MODEL_DIR = os.path.join(OUTPUT_DIR, "models/r9")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots/r9")

for d in [DATA_DIR, LOG_DIR, OUTPUT_DIR, MODEL_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# Training parameters
BATCH_SIZE = 128
EPOCHS_BASELINE = 5
EPOCHS_EXPERT = 5
EPOCHS_MANAGER = 8

LR_BASELINE = 0.001
LR_EXPERT = 0.001
LR_MANAGER = 0.001

NUM_CLASSES = 10

# MoE task definitions (replicated per rank)
TASK_DEFINITIONS = {
    0: [0, 1, 2, 3],
    1: [4, 5, 6],
    2: [7, 8, 9]
}

NUM_TASKS = 3
MASK_VALUE = -1e9

BASELINE_LOG = os.path.join(LOG_DIR, "baseline_metrics.csv")
MANAGER_LOG  = os.path.join(LOG_DIR, "manager_metrics.csv")
EXPERT_LOG_FORMAT = os.path.join(LOG_DIR, "expert_{}_metrics.csv")
