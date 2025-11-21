import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64], latent_dim=20):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder layers
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder layers
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, hidden_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
    
    def compute_anomaly_score(self, x, num_samples=100):
        with torch.no_grad():
            batch_anomaly_scores = []
            
            for _ in range(num_samples):
                recon_x, mu, logvar = self.forward(x)
                recon_prob = -F.mse_loss(recon_x, x, reduction='none').mean(dim=1)
                batch_anomaly_scores.append(recon_prob.cpu().numpy())
            
            anomaly_scores = -np.mean(batch_anomaly_scores, axis=0)
            
        return anomaly_scores

def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss

class VAETrainer:
    def __init__(self, model, optimizer, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.model.to(self.device)
        self.train_losses = []
        self.val_losses = []
    
    def train(self, train_loader, val_loader, epochs=100, beta=1.0, patience=10):
        self.model.train()
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training
            train_epoch_loss = 0
            self.model.train()
            for batch_idx, (data, _) in enumerate(train_loader):
                data = data.to(self.device)
                self.optimizer.zero_grad()
                
                recon_batch, mu, logvar = self.model(data)
                loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, logvar, beta)
                
                loss.backward()
                self.optimizer.step()
                
                train_epoch_loss += loss.item()
            
            # Validation
            val_epoch_loss = 0
            self.model.eval()
            with torch.no_grad():
                for data, _ in val_loader:
                    data = data.to(self.device)
                    recon_batch, mu, logvar = self.model(data)
                    loss, _, _ = vae_loss(recon_batch, data, mu, logvar, beta)
                    val_epoch_loss += loss.item()
            
            train_epoch_loss /= len(train_loader.dataset)
            val_epoch_loss /= len(val_loader.dataset)
            
            self.train_losses.append(train_epoch_loss)
            self.val_losses.append(val_epoch_loss)
            
            # Early stopping
            if val_epoch_loss < best_val_loss:
                best_val_loss = val_epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
            
            if (epoch + 1) % 20 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_epoch_loss:.4f}, Val Loss: {val_epoch_loss:.4f}')
    
    def plot_training_history(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()

def prepare_data(normal_data, anomalous_data=None, test_size=0.2, val_size=0.2, batch_size=64):
    scaler = StandardScaler()
    normal_data_scaled = scaler.fit_transform(normal_data)
    
    X_temp, X_test_normal = train_test_split(normal_data_scaled, test_size=test_size, random_state=42)
    X_train, X_val = train_test_split(X_temp, test_size=val_size, random_state=42)
    
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.zeros(len(X_train)))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.zeros(len(X_val)))
    test_normal_dataset = TensorDataset(torch.FloatTensor(X_test_normal), torch.zeros(len(X_test_normal)))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_normal_loader = DataLoader(test_normal_dataset, batch_size=batch_size, shuffle=False)
    
    test_anomalous_loader = None
    if anomalous_data is not None:
        anomalous_data_scaled = scaler.transform(anomalous_data)
        test_anomalous_dataset = TensorDataset(torch.FloatTensor(anomalous_data_scaled), torch.ones(len(anomalous_data)))
        test_anomalous_loader = DataLoader(test_anomalous_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_normal_loader, test_anomalous_loader, scaler

class AnomalyEvaluator:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(self.device)
        self.model.eval()
    
    def compute_anomaly_scores(self, dataloader, num_samples=100):
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for data, labels in dataloader:
                data = data.to(self.device)
                batch_scores = self.model.compute_anomaly_score(data, num_samples)
                all_scores.extend(batch_scores)
                all_labels.extend(labels.numpy())
        
        return np.array(all_scores), np.array(all_labels)
    
    def evaluate_performance(self, normal_scores, anomalous_scores):
        scores = np.concatenate([normal_scores, anomalous_scores])
        labels = np.concatenate([np.zeros_like(normal_scores), np.ones_like(anomalous_scores)])
        
        roc_auc = roc_auc_score(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = auc(recall, precision)
        
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = scores[np.argsort(scores)[optimal_idx]]
        
        return {
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'optimal_threshold': optimal_threshold,
            'optimal_f1': f1_scores[optimal_idx],
            'precision': precision[optimal_idx],
            'recall': recall[optimal_idx]
        }
    
    def plot_results(self, normal_scores, anomalous_scores, metrics):
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Score distributions
        axes[0, 0].hist(normal_scores, bins=50, alpha=0.7, label='Normal', density=True)
        axes[0, 0].hist(anomalous_scores, bins=50, alpha=0.7, label='Anomalous', density=True)
        axes[0, 0].axvline(metrics['optimal_threshold'], color='red', linestyle='--', 
                          label=f'Optimal Threshold: {metrics["optimal_threshold"]:.3f}')
        axes[0, 0].set_xlabel('Anomaly Score')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].set_title('Distribution of Anomaly Scores')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # ROC Curve
        from sklearn.metrics import roc_curve
        scores = np.concatenate([normal_scores, anomalous_scores])
        labels = np.concatenate([np.zeros_like(normal_scores), np.ones_like(anomalous_scores)])
        fpr, tpr, _ = roc_curve(labels, scores)
        axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, 
                       label=f'ROC curve (AUC = {metrics["roc_auc"]:.3f})')
        axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel('False Positive Rate')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_title('Receiver Operating Characteristic')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        from sklearn.metrics import precision_recall_curve
        precision, recall, _ = precision_recall_curve(labels, scores)
        axes[1, 0].plot(recall, precision, color='blue', lw=2,
                       label=f'PR curve (AUC = {metrics["pr_auc"]:.3f})')
        axes[1, 0].set_xlim([0.0, 1.0])
        axes[1, 0].set_ylim([0.0, 1.05])
        axes[1, 0].set_xlabel('Recall')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_title('Precision-Recall Curve')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Metrics summary
        metric_names = ['ROC AUC', 'PR AUC', 'Optimal F1', 'Precision', 'Recall']
        metric_values = [metrics['roc_auc'], metrics['pr_auc'], 
                        metrics['optimal_f1'], metrics['precision'], metrics['recall']]
        
        bars = axes[1, 1].bar(metric_names, metric_values, color=['skyblue', 'lightcoral', 
                                                                'lightgreen', 'gold', 'plum'])
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Performance Metrics Summary')
        axes[1, 1].set_ylim(0, 1)
        
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()

def generate_synthetic_data(n_normal=1000, n_anomalous=200, input_dim=50, contamination=0.1):
    normal_data = np.random.multivariate_normal(
        mean=np.zeros(input_dim),
        cov=np.eye(input_dim),
        size=n_normal
    )
    
    anomalous_data = np.random.multivariate_normal(
        mean=np.ones(input_dim) * contamination,
        cov=np.eye(input_dim) * 1.5,
        size=n_anomalous
    )
    
    return normal_data, anomalous_data

def run_complete_example():
    print("Step 1: Generating synthetic data...")
    normal_data, anomalous_data = generate_synthetic_data()
    
    print("Step 2: Preparing data loaders...")
    train_loader, val_loader, test_normal_loader, test_anomalous_loader, scaler = prepare_data(
        normal_data, anomalous_data
    )
    
    print("Step 3: Initializing VAE model...")
    input_dim = normal_data.shape[1]
    model = VAE(input_dim=input_dim, hidden_dims=[128, 64], latent_dim=20)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    print("Step 4: Training VAE...")
    trainer = VAETrainer(model, optimizer)
    trainer.train(train_loader, val_loader, epochs=100, beta=0.1, patience=15)
    
    print("Step 5: Evaluating anomaly detection performance...")
    evaluator = AnomalyEvaluator(model)
    
    normal_scores, normal_labels = evaluator.compute_anomaly_scores(test_normal_loader)
    anomalous_scores, anomalous_labels = evaluator.compute_anomaly_scores(test_anomalous_loader)
    
    metrics = evaluator.evaluate_performance(normal_scores, anomalous_scores)
    
    print("\n" + "="*50)
    print("ANOMALY DETECTION PERFORMANCE SUMMARY")
    print("="*50)
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PR-AUC: {metrics['pr_auc']:.4f}")
    print(f"Optimal F1-Score: {metrics['optimal_f1']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Optimal Threshold: {metrics['optimal_threshold']:.4f}")
    
    print("\nStep 6: Generating visualizations...")
    evaluator.plot_results(normal_scores, anomalous_scores, metrics)
    trainer.plot_training_history()
    
    return model, trainer, evaluator, metrics

# Run the complete example
if __name__ == "__main__":
    model, trainer, evaluator, metrics = run_complete_example()