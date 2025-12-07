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

# One-hot encode a DNA sequence
def one_hot_encode(seq):
    # A,C,G,T,N = 0,1,2,3,4
    mapping = {"A":0, "C":1, "G":2, "T":3}
    L = len(seq)
    arr = torch.zeros(5, L, dtype=torch.float32)

    for i, b in enumerate(seq):
        arr[mapping.get(b, 4), i] = 1.0  # unknown→N channel

    return arr



class CREDataset(Dataset):
    def __init__(self, sequences, labels, max_len=200):
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        y = torch.tensor(self.labels[idx], dtype=torch.float32)

        # 1-hot encode
        x = one_hot_encode(seq)   # shape: (5, L)

        return x, y

def collate_fn(batch):
    xs, ys = zip(*batch)

    # Find max length in batch
    max_len = max(x.shape[1] for x in xs)

    padded = []
    for x in xs:
        L = x.shape[1]
        if L < max_len:
            pad = torch.zeros(5, max_len - L)
            x = torch.cat([x, pad], dim=1)
        padded.append(x)

    X = torch.stack(padded)     # (B,5,L)
    Y = torch.stack(ys)

    return X, Y


cre_activity = pd.read_csv("Table_S2__MPRA_dataset.txt", sep="\t")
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



train_ds = CREDataset(train_seqs, train_labels, max_len=200)
val_ds   = CREDataset(val_seqs, val_labels, max_len=200)
test_ds  = CREDataset(test_seqs, test_labels, max_len=200)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, collate_fn=collate_fn)
val_loader  = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=collate_fn)




# ---------------------------------------------------------
#  YOUR MODEL HERE (must output shape: (batch,))
# ---------------------------------------------------------
class K562_Regressor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone   # ESM / CNN / Transformer / HyenaDNA
        hidden = 512
        self.reg_head = nn.Sequential(
            nn.Linear(backbone.hidden_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, input_ids, attention_mask):
        """
        backbone(...) should return embeddings of shape (B, hidden)
        """
        emb = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        x = self.reg_head(emb)           # (B,1)
        return x.squeeze(-1)             # (B,)


# ---------------------------------------------------------
#  PEARSON CORRELATION (safe)
# ---------------------------------------------------------
def compute_pcc(preds, labels):
    preds = preds.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    if np.std(preds) == 0 or np.std(labels) == 0:
        return 0.0
    return pearsonr(preds, labels)[0]


# ---------------------------------------------------------
#  TRAINING LOOP
# ---------------------------------------------------------
def train_k562(model, train_loader, val_loader, device, epochs=10, lr=1e-4):

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.to(device)

    for epoch in range(1, epochs + 1):

        # -------------------------
        # TRAIN
        # -------------------------
        model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].float().to(device)

            preds = model(input_ids, attention_mask)
            loss = loss_fn(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": total_loss / (len(pbar)+1)})

        # -------------------------
        # VALIDATION PCC
        # -------------------------
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].float().to(device)

                preds = model(input_ids, attention_mask)

                all_preds.append(preds)
                all_labels.append(labels)

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)

        val_pcc = compute_pcc(all_preds, all_labels)

        print(f"\n>>> Epoch {epoch} Validation PCC = {val_pcc:.4f}\n")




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


from scipy.stats import pearsonr
import numpy as np
from tqdm import tqdm

def compute_pcc(preds, labels):
    preds = preds.detach().cpu().numpy()
    labels = labels.detach().cpu().numpy()
    if preds.std() == 0 or labels.std() == 0:
        return 0.0
    return pearsonr(preds, labels)[0]

def train_k562(model, train_loader, val_loader, device, epochs=10, lr=1e-4):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val_pcc = -1.0

    for ep in range(1, epochs+1):
        # --------------------- TRAIN ---------------------
        model.train()
        running = 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}")
        for X, Y in pbar:
            X, Y = X.to(device), Y.to(device)

            pred = model(X)
            loss = loss_fn(pred, Y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item()
            pbar.set_postfix(loss=running/len(pbar))

        # --------------------- VALIDATION ---------------------
        model.eval()
        all_p, all_y = [], []

        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                p = model(X)
                all_p.append(p)
                all_y.append(Y)

        all_p = torch.cat(all_p)
        all_y = torch.cat(all_y)

        val_pcc = compute_pcc(all_p, all_y)
        print(f"\n>>> Epoch {ep}  Validation PCC = {val_pcc:.4f}\n")

        if val_pcc > best_val_pcc:
            best_val_pcc = val_pcc
            torch.save(model.state_dict(), "../Data/sanity_model_best.pth")
            print(f"*** New best model saved with PCC = {best_val_pcc:.4f} ***\n")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

backbone = CNNBackbone()
model = K562_Regressor(backbone)

train_k562(model, train_loader, val_loader, device, epochs=10, lr=5e-3)
