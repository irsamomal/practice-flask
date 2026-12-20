import numpy as np
import torch
import torch.nn as nn

PP_TABLE = {
    "A": [1.0, 0.0, 1.0],
    "G": [0.8, 0.5, 1.0],
    "C": [0.2, 0.5, 0.0],
    "T": [0.0, 1.0, 0.0],
    "N": [0.0, 0.0, 0.0],
}
PP_DIM = len(next(iter(PP_TABLE.values())))

def encode_pp_sequences(seqs, seq_len=351):
    arr = np.zeros((len(seqs), PP_DIM, seq_len), dtype=np.float32)
    for i, seq in enumerate(seqs):
        s = seq.upper()[:seq_len]
        for j, base in enumerate(s):
            arr[i, :, j] = PP_TABLE.get(base, PP_TABLE["N"])
    return arr

class CNNBiLSTM(nn.Module):
    def __init__(self, in_channels=3, conv_channels=64, lstm_hidden=64, num_classes=2, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
        )
        self.bilstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, x):
        h = self.conv(x)
        h = h.transpose(1, 2)
        out, _ = self.bilstm(h)
        pooled = out.mean(dim=1)
        return self.head(pooled)
