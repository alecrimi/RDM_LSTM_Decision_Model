import torch
import torch.nn as nn
import numpy as np

# ==========================================================
# 1. GENERATE TRIALS
# ==========================================================

def generate_rdm_trials(num_trials=500, T=200, mode="simple", N_mt=100):
    """
    Generate RDM trials for an LSTM agent.

    mode = "simple"  -> input is [coherence, direction]
    mode = "mt"      -> input is population activity of MT-like neurons
    """
    X_list = []
    y_list = []

    for _ in range(num_trials):
        # Randomly pick direction: -1 (left) or +1 (right)
        direction = np.random.choice([-1, 1])
        # Random coherence level
        coherence = np.random.choice([0.0, 0.1, 0.2, 0.4, 0.8])

        if mode == "simple":
            # Input is constant across time
            x = np.tile([coherence, direction], (T, 1))

        elif mode == "mt":
            # MT-like population
            pref = np.concatenate([np.ones(N_mt//2), -np.ones(N_mt//2)])
            rates = 10 + 40 * coherence * (pref == direction)
            # Poisson firing per time step
            x = np.random.poisson(rates, size=(T, N_mt))

        X_list.append(x.astype(np.float32))
        y_list.append(0 if direction == -1 else 1)

    X = np.stack(X_list)           # shape (trials, T, features)
    y = torch.tensor(y_list)       # 0 = left, 1 = right
    return torch.tensor(X), y

# ==========================================================
# 2. LSTM DECISION NETWORK
# ==========================================================

class RDM_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch, T, features)
        h, _ = self.lstm(x)           # h shape: (batch, T, hidden_dim)
        h_last = h[:, -1, :]          # take last time step
        out = self.fc(h_last)
        return out, h                 # also return hidden states


def train_model(model, X, y, epochs=20, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        acc = (logits.argmax(1) == y).float().mean()
        print(f"Epoch {epoch+1}: loss={loss.item():.3f} acc={acc.item():.3f}")

model.eval()
logits, hidden_states = model(X)

# hidden_states shape = (trials, T, hidden_dim)
print(hidden_states.shape)

