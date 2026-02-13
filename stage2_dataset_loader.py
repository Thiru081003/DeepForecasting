import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

# -----------------------------
# Load data from Stage 1
# -----------------------------
df = pd.read_csv("synthetic_data.csv")  # <- Save your Stage 1 output as synthetic_data.csv
print("Data shape:", df.shape)

# Convert DataFrame to numpy array
data = df.values
X = data[:, :-1]   # all columns except target
y = data[:, -1]    # target column

# -----------------------------
# Create a custom Dataset
# -----------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_length=20):
        self.X = X
        self.y = y
        self.seq_length = seq_length

    def __len__(self):
        return len(self.X) - self.seq_length

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.seq_length]
        y_seq = self.y[idx + self.seq_length]
        return torch.tensor(x_seq, dtype=torch.float32), torch.tensor(y_seq, dtype=torch.float32)

# -----------------------------
# Split train/test
# -----------------------------
split = int(0.8 * len(X))
train_X, test_X = X[:split], X[split:]
train_y, test_y = y[:split], y[split:]

train_dataset = TimeSeriesDataset(train_X, train_y, seq_length=20)
test_dataset = TimeSeriesDataset(test_X, test_y, seq_length=20)

# -----------------------------
# Create DataLoaders
# -----------------------------
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Test the DataLoader
for batch_X, batch_y in train_loader:
    print("Batch X shape:", batch_X.shape)  # (batch, seq_len, features)
    print("Batch y shape:", batch_y.shape)
    break
