# %% ---------------------------------------------------------
# Imports & basic setup
# ------------------------------------------------------------
import os, math, random
import numpy as np
import pandas as pd
from tqdm import tqdm
from Levenshtein import distance as levenshtein

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append("boda2")  # boda path
import boda
from boda.model import BassetBranched

torch.set_float32_matmul_precision("high")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# %% ---------------------------------------------------------
# Paths (edit if needed)
# ------------------------------------------------------------
CKPT_PATH = "../Data/torch_checkpoint.pt"
MPRA_PATH = "../Data/Table_S2__MPRA_dataset.txt"

import argparse
torch.serialization.add_safe_globals({'Namespace': argparse.Namespace})

ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)

hparams = ckpt["model_hparams"]        # argparse.Namespace
state_dict = ckpt["model_state_dict"]  # OrderedDict
input_len = hparams.input_len          # should be 600

model = BassetBranched(**vars(hparams))
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()


# %% ---------------------------------------------------------
# Build flanks (MPRA upstream/downstream)
# ------------------------------------------------------------
mpra_up = boda.common.constants.MPRA_UPSTREAM
mpra_down = boda.common.constants.MPRA_DOWNSTREAM

left_pad_len  = (input_len - 200) // 2
right_pad_len = (input_len - 200) - left_pad_len

left_flank = boda.common.utils.dna2tensor(mpra_up[-left_pad_len:]).unsqueeze(0)
right_flank = boda.common.utils.dna2tensor(mpra_down[:right_pad_len]).unsqueeze(0)


flank_builder = boda.common.utils.FlankBuilder(
    left_flank=left_flank.to(DEVICE),
    right_flank=right_flank.to(DEVICE),
).to(DEVICE)

# %% ---------------------------------------------------------
# Helper: core one-hot <-> sequence string
# ------------------------------------------------------------
DNA_ALPHABET = ['A', 'C', 'G', 'T']  # just for decoding

def seq_to_onehot(seq: str) -> torch.Tensor:
    """
    Uses boda.common.utils.dna2tensor for consistency.
    Returns: (4, L) float tensor on CPU.
    """
    return boda.common.utils.dna2tensor(seq)

def onehot_to_seq(core_onehot: torch.Tensor) -> str:
    """
    core_onehot: (4, L) tensor, values ~{0,1}
    Returns string of length L over DNA_ALPHABET.
    """
    idx = core_onehot.argmax(dim=0).cpu().numpy()  # (L,)
    return "".join(DNA_ALPHABET[i] for i in idx)

# %% ---------------------------------------------------------
# Helper: evaluate K562 prediction for a core tensor
# ------------------------------------------------------------
@torch.no_grad()
def eval_k562(model, flank_builder, core_onehot: torch.Tensor, target_idx: int = 0) -> float:
    """
    core_onehot: (4, Lcore) on CPU or CUDA
    Returns scalar prediction for output[target_idx] with RC-averaging.
    """
    core = core_onehot.unsqueeze(0).to(DEVICE)          # (1, 4, Lcore)
    full = flank_builder(core)                          # (1, 4, 600)


    preds_fwd = model(full)            
    preds_rc  = model(full.flip(dims=[1, 2]))           # (1, 3)
    preds = (preds_fwd + preds_rc) / 2.0                # (1, 3)

    return preds[0, target_idx].item()

# %% ---------------------------------------------------------
# Load BODA model checkpoint (BassetBranched)
# ------------------------------------------------------------




print("Loaded BODA model from:", CKPT_PATH)

cre_activity = pd.read_csv(MPRA_PATH, sep="\t")
sequences = cre_activity['sequence'].tolist()
labels = cre_activity['K562_log2FC'].tolist()
chr_list = cre_activity["chr"].tolist()
import numpy as np

chr_arr = np.array(chr_list)

test_mask = (chr_arr == "9") | (chr_arr == "21") | (chr_arr == "X")
val_mask  = (chr_arr == "7") | (chr_arr == "13")
train_mask = ~(test_mask | val_mask)


train_seqs = [sequences[i] for i in range(len(sequences)) if train_mask[i]]
train_labels = [labels[i] for i in range(len(labels)) if train_mask[i]]
val_seqs = [sequences[i] for i in range(len(sequences)) if val_mask[i]]
val_labels = [labels[i] for i in range(len(labels)) if val_mask[i]]
test_seqs = [sequences[i] for i in range(len(sequences)) if test_mask[i]]
test_labels = [labels[i] for i in range(len(labels)) if test_mask[i]]



# infer on all test sequences
preds = []
real_vals = []
for i, seq in tqdm(enumerate(test_seqs[:100]), total=len(test_seqs[:100])):
    # print(f"Sequence {i+1}/{len(test_seqs)}:")
    if len(seq) != 200:
        continue
    core_oh = seq_to_onehot(seq)   # (4, Lcore)
    pred = eval_k562(model, flank_builder, core_oh, target_idx=0)
    preds.append(pred)
    real_vals.append(test_labels[i])
    # print(f"Predicted K562 activity: {pred:.4f}\n")

# calculate PCC
preds_arr = np.array(preds)
real_arr = np.array(real_vals)
pcc = np.corrcoef(preds_arr, real_arr)[0,1]
print(f"Test set Pearson correlation (K562): {pcc:.4f}")