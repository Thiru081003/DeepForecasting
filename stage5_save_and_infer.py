# stage5_save_and_infer.py
import torch
import json
import numpy as np
from stage3_attention_model import Encoder, Decoder, Seq2Seq

# ---------- Save model ----------
def save_model(model, path="attention_model.pt"):
    torch.save(model.state_dict(), path)
    print(f"Saved model to {path}")

# ---------- Load model ----------
def load_model(path="attention_model.pt", input_dim=5, hidden_dim=64, output_dim=1, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = Encoder(input_dim, hidden_dim)
    decoder = Decoder(hidden_dim, output_dim)
    model = Seq2Seq(encoder, decoder).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device

# ---------- Inference utility ----------
def predict_from_numpy(model, device, X_seq_np):
    """
    X_seq_np: numpy array shape (seq_len, input_dim) or (batch, seq_len, input_dim)
    returns numpy predictions shape (batch,)
    """
    model.eval()
    with torch.no_grad():
        if X_seq_np.ndim == 2:
            X_seq_np = np.expand_dims(X_seq_np, 0)
        X = torch.tensor(X_seq_np, dtype=torch.float32).to(device)
        pred = model(X).squeeze().cpu().numpy()
    return pred

# Example usage
if __name__ == "__main__":
    # load model (make sure you previously saved it)
    model, device = load_model("attention_model.pt")
    # fake input
    x = np.random.randn(20, 5)   # seq_len=20, input_dim=5
    out = predict_from_numpy(model, device, x)
    print("Pred:", out)
