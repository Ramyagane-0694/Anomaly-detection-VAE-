#VAE Architecture
import torch
import torch.nn as nn

# ENCODER
class Encoder(nn.Module):
    def __init__(self, input_dim=2, latent_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


# REPARAMETERIZATION
def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

# DECODER
class Decoder(nn.Module):
    def __init__(self, input_dim=2, latent_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 16)
        self.fc2 = nn.Linear(16, input_dim)

    def forward(self, z):
        h = torch.relu(self.fc1(z))
        return self.fc2(h)

# FULL VAE
class VAE(nn.Module):
    def __init__(self, input_dim=2, latent_dim=2):
        super().__init__()
        self.encoder = Encoder(input_dim, latent_dim)
        self.decoder = Decoder(input_dim, latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    #dataset with anomalies
from sklearn.datasets import make_blobs
import numpy as np
import torch

# Normal data
X_normal, _ = make_blobs(n_samples=2000, centers=1, cluster_std=0.6, random_state=42)

# Inject anomalies manually
X_anomaly = np.random.uniform(low=-8, high=8, size=(200, 2))

# Combine
X = np.vstack([X_normal, X_anomaly])
y = np.hstack([np.zeros(len(X_normal)), np.ones(len(X_anomaly))])   # 1 = anomaly

# Train on ONLY NORMAL data
X_train = torch.tensor(X[y==0][:1500], dtype=torch.float32)

# Validation includes some anomalies
X_val = torch.tensor(X[1500:1800], dtype=torch.float32)
y_val = torch.tensor(y[1500:1800], dtype=torch.float32)

# Test set
X_test = torch.tensor(X[1800:], dtype=torch.float32)
y_test = torch.tensor(y[1800:], dtype=torch.float32)


#Hyperparameter sweep
from torch.utils.data import DataLoader

def vae_loss(recon, x, mu, logvar, beta=1.0):
    recon_loss = nn.MSELoss()(recon, x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kl


def train_vae(latent_dim, beta):
    model = VAE(latent_dim=latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(X_train, batch_size=32, shuffle=True)

    for epoch in range(15):
        for batch in loader:
            recon, mu, logvar = model(batch)
            loss = vae_loss(recon, batch, mu, logvar, beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


# Hyperparameters to test
latent_list = [2, 4]
beta_list = [0.5, 1.0]

results = []

for ld in latent_list:
    for b in beta_list:
        model = train_vae(ld, b)

        # Compute validation reconstruction errors
        with torch.no_grad():
            recon, mu, logvar = model(X_val)
            val_loss = vae_loss(recon, X_val, mu, logvar, beta=b).item()

        results.append((ld, b, val_loss))
        print(f"latent={ld}, beta={b}, val_loss={val_loss}")

#Anomaly scoring:

from sklearn.metrics import roc_auc_score, roc_curve, f1_score

def anomaly_score(model, X):
    with torch.no_grad():
        recon, mu, logvar = model(X)
        recon_error = ((X - recon)**2).sum(dim=1)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return (recon_error + kl).numpy()

# Pick best model from tuning (example)
best_model = train_vae(latent_dim=4, beta=1.0)

scores = anomaly_score(best_model, X_test)

# AUC
auc = roc_auc_score(y_test, scores)
print("AUC =", auc)

# Threshold (95th percentile)
threshold = np.percentile(scores[y_test==0], 95)
print("Threshold =", threshold)

# Predictions
y_pred = (scores > threshold).astype(int)

# F1 Score
f1 = f1_score(y_test, y_pred)
print("F1 =", f1)

