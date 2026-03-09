import os

import torch


PROJECT_ROOT = "/Users/in-divye.singh/Documents/Projects/Misc/CNN_visualisation"
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MNIST_DIR = os.path.join(PROJECT_ROOT, "mnist_data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")

DEFAULT_SEED = 42
DEFAULT_IMAGE_SIZE = 128
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 3
DEFAULT_LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
