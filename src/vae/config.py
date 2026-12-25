from pathlib import Path


HIDDEN_CHANNELS = (64, 128)

NUM_RES_BLOCKS = 1

BATCH_SIZE = 128

LR = 1e-3

N_EPOCHS = 50

SEED = 70766

# Constant even if testing runs on different seeds so validation data is the same
SPLIT_SEED = 70766

# Specific to AE and VAE
LATENT_DIM = 16

# Specific to VQVAE
NUM_EMBEDDINGS = 512
EMBEDDING_DIM = 64
COMMITMENT_COST = 0.25

# Paths
ROOT_DIR = Path(__file__).resolve().parents[2]
PLOTS_DIR = ROOT_DIR / "plots" # Ignored
FIGS_DIR = ROOT_DIR / "docs" / "figures" # Committed
