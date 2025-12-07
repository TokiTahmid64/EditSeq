
import torch
import torch.nn as nn
import torch.nn.functional as F



import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from scipy.stats import pearsonr



import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch


# =========================================================
#  BACKBONE: 1D CNN ENCODER
# =========================================================
class CNNBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = 512

        # INPUT = One-hot → 5 channels
        self.conv1 = nn.Conv1d(5, 128, kernel_size=15, padding=7)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=11, padding=5)
        self.conv3 = nn.Conv1d(256, 512, kernel_size=7, padding=3)

        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x shape: (B, 5, L)
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv3(x))
        x = self.pool(x).squeeze(-1)
        return x


# =========================================================
#  REGRESSION HEAD
# =========================================================
class K562_Regressor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

        self.reg_head = nn.Sequential(
            nn.Linear(backbone.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        emb = self.backbone(x)        # (B, hidden)
        out = self.reg_head(emb)      # (B,1)
        return out.squeeze(-1)        # (B,)


backbone = CNNBackbone()
model = K562_Regressor(backbone)
model.load_state_dict(torch.load("../Data/sanity_model_best.pth"))
model.to('cuda')
model.eval()



# One-hot encode a DNA sequence
def one_hot_encode(seq):
    # A,C,G,T,N = 0,1,2,3,4
    mapping = {"A":0, "C":1, "G":2, "T":3}
    L = len(seq)
    arr = torch.zeros(5, L, dtype=torch.float32)

    for i, b in enumerate(seq):
        arr[mapping.get(b, 4), i] = 1.0  # unknown→N channel

    return arr

def predict_sequences(model, seq_list):
    preds = []
    with torch.no_grad():
        for seq in seq_list:
            x = one_hot_encode(seq).unsqueeze(0).to('cuda')  # (1, 5, L)
            p = model(x).item()
            preds.append(p)
    return preds


cre_activity = pd.read_csv("../Data/Table_S2__MPRA_dataset.txt", sep="\t")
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
    core_oh = one_hot_encode(seq)   # (5, Lcore)
    pred = model(core_oh.unsqueeze(0).to('cuda')).item()
    preds.append(pred)
    real_vals.append(test_labels[i])
    # print(f"Predicted K562 activity: {pred:.4f}\n")

# calculate PCC
preds_arr = np.array(preds)
real_arr = np.array(real_vals)
pcc = np.corrcoef(preds_arr, real_arr)[0,1]
print(f"Test set Pearson correlation (K562): {pcc:.4f}")