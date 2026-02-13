import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import pandas as pd
from stage3_attention_model import Encoder, Decoder, Seq2Seq
from stage2_dataset_loader import TimeSeriesDataset

# -------------------------------------------------------
# Load dataset again (from Stage 1 CSV)
# -------------------------------------------------------
df = pd.read_csv("synthetic_data.csv")
data = df.values
X, y = data[:, :-1], data[:, -1]

split = int(0.8 * len(X))
train_X, test_X = X[:split], X[split:]
train_y, test_y = y[:split], y[split:]

seq_length = 20
train_dataset = TimeSeriesDataset(train_X, train_y, seq_length)
test_dataset = TimeSeriesDataset(test_X, test_y, seq_length)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# -------------------------------------------------------
# Model setup
# -------------------------------------------------------
input_dim = 5
hidden_dim = 64
output_dim = 1

encoder = Encoder(input_dim, hidden_dim)
decoder = Decoder(hidden_dim, output_dim)
model = Seq2Seq(encoder, decoder)

# Baseline model: Simple LSTM (no attention)
baseline_model = nn.LSTM(input_dim, hidden_dim, batch_first=True)
baseline_fc = nn.Linear(hidden_dim, output_dim)

# -------------------------------------------------------
# Training setup
# -------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, baseline_model, baseline_fc = model.to(device), baseline_model.to(device), baseline_fc.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------------------------------------------------------
# Training function
# -------------------------------------------------------
def train_model(model, loader, optimizer, criterion, epochs=5):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch).squeeze()
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(loader):.4f}")

# -------------------------------------------------------
# Evaluation function
# -------------------------------------------------------
def evaluate_model(model, loader):
    model.eval()
    preds, actuals = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            output = model(X_batch).squeeze().cpu().numpy()
            preds.extend(output)
            actuals.extend(y_batch.numpy())
    mse = mean_squared_error(actuals, preds)
    mape = mean_absolute_percentage_error(actuals, preds)
    return mse, mape

# -------------------------------------------------------
# Train and Evaluate Attention Model
# -------------------------------------------------------
print("\nTraining Attention-based Model...")
train_model(model, train_loader, optimizer, criterion, epochs=5)
mse_attn, mape_attn = evaluate_model(model, test_loader)

# -------------------------------------------------------
# Train and Evaluate Baseline LSTM
# -------------------------------------------------------
print("\nTraining Baseline LSTM Model...")
optimizer_base = optim.Adam(list(baseline_model.parameters()) + list(baseline_fc.parameters()), lr=0.001)

baseline_model.train()
for epoch in range(5):
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer_base.zero_grad()
        outputs, _ = baseline_model(X_batch)
        preds = baseline_fc(outputs[:, -1, :]).squeeze()
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer_base.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/5], Loss: {total_loss/len(train_loader):.4f}")

# Evaluate baseline model
baseline_model.eval()
preds, actuals = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs, _ = baseline_model(X_batch)
        pred = baseline_fc(outputs[:, -1, :]).squeeze().cpu().numpy()
        preds.extend(pred)
        actuals.extend(y_batch.numpy())

mse_base = mean_squared_error(actuals, preds)
mape_base = mean_absolute_percentage_error(actuals, preds)

# -------------------------------------------------------
# Print Results
# -------------------------------------------------------
print("\n📊 Model Performance Comparison:")
print(f"Attention Model - MSE: {mse_attn:.6f}, MAPE: {mape_attn:.6f}")
print(f"Baseline LSTM  - MSE: {mse_base:.6f}, MAPE: {mape_base:.6f}")

if mse_attn < mse_base:
    print("\n✅ Attention model performs better than baseline LSTM!")
else:
    print("\n⚙️ Baseline LSTM performs better; tune hyperparameters for improvement.")
