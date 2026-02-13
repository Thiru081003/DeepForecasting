import torch
import torch.nn as nn

# --------------------------------------
# Encoder: processes input sequence
# --------------------------------------
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1):
        super(Encoder, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
    def forward(self, x):
        outputs, (hidden, cell) = self.lstm(x)
        return outputs, (hidden, cell)

# --------------------------------------
# Attention Mechanism
# --------------------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
    
    def forward(self, hidden, encoder_outputs):
        # hidden: (batch, hidden_dim)
        # encoder_outputs: (batch, seq_len, hidden_dim)
        seq_len = encoder_outputs.size(1)
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = torch.softmax(self.v(energy).squeeze(2), dim=1)
        return attention

# --------------------------------------
# Decoder with Attention
# --------------------------------------
class Decoder(nn.Module):
    def __init__(self, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = Attention(hidden_dim)
        self.lstm = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, input, hidden, cell, encoder_outputs):
        # input: (batch, 1, hidden_dim)
        attn_weights = self.attention(hidden[-1], encoder_outputs)
        attn_weights = attn_weights.unsqueeze(1)
        context = torch.bmm(attn_weights, encoder_outputs)
        lstm_input = torch.cat((input, context), dim=2)
        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell

# --------------------------------------
# Combined Seq2Seq Model
# --------------------------------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, src):
        encoder_outputs, (hidden, cell) = self.encoder(src)
        input_decoder = src[:, -1:, :]  # last time step as initial input
        output, hidden, cell = self.decoder(input_decoder, hidden, cell, encoder_outputs)
        return output

# --------------------------------------
# Example Usage
# --------------------------------------
if __name__ == "__main__":
    input_dim = 5      # same as your number of features
    hidden_dim = 64
    output_dim = 1

    encoder = Encoder(input_dim, hidden_dim)
    decoder = Decoder(hidden_dim, output_dim)
    model = Seq2Seq(encoder, decoder)

    x = torch.randn(32, 20, input_dim)  # (batch, seq_len, features)
    y_pred = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", y_pred.shape)
