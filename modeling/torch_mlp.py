"""
torch_mlp.py - Dense neural network (MLP) in PyTorch, wrapped as a
scikit-learn regressor. It therefore uses exactly the same preprocessing
pipeline, cross-validation folds and metrics as the classical ML models.
"""
import copy

import numpy as np
import torch
from torch import nn
from sklearn.base import BaseEstimator, RegressorMixin


class TorchMLPRegressor(RegressorMixin, BaseEstimator):
    """Linear -> ReLU -> Dropout blocks, MSE loss, AdamW, early stopping."""

    def __init__(self, hidden_layers=(128, 64), dropout=0.2, lr=1e-3,
                 weight_decay=1e-4, batch_size=64, max_epochs=500,
                 patience=30, val_fraction=0.15, random_state=42):
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _build(self, n_inputs):
        layers, prev = [], n_inputs
        for h in self.hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # one output: the (log) price
        return nn.Sequential(*layers)

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        rng = np.random.RandomState(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()

        # Standardise the target internally (easier optimisation)
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        y = (y - self.y_mean_) / self.y_std_

        # Internal validation split for early stopping (training data only)
        idx = rng.permutation(len(X))
        n_val = max(1, int(len(X) * self.val_fraction))
        val, tr = idx[:n_val], idx[n_val:]
        X_tr, y_tr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr])
        X_val, y_val = torch.from_numpy(X[val]), torch.from_numpy(y[val])

        self.model_ = self._build(X.shape[1])
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr,
                                      weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()
        gen = torch.Generator().manual_seed(self.random_state)

        best_loss, best_state, wait = float("inf"), None, 0
        self.history_ = {"train_loss": [], "val_loss": []}

        for _ in range(self.max_epochs):
            # --- training ---
            self.model_.train()
            perm = torch.randperm(len(X_tr), generator=gen)
            total = 0.0
            for i in range(0, len(X_tr), self.batch_size):
                batch = perm[i:i + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(X_tr[batch]).squeeze(1), y_tr[batch])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)

            # --- validation ---
            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(X_val).squeeze(1), y_val).item()
            self.history_["train_loss"].append(total / len(X_tr))
            self.history_["val_loss"].append(val_loss)

            # --- early stopping ---
            if val_loss < best_loss - 1e-5:
                best_loss, wait = val_loss, 0
                best_state = copy.deepcopy(self.model_.state_dict())
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model_.load_state_dict(best_state)  # restore the best epoch
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"])) + 1
        return self

    def predict(self, X):
        X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.model_.eval()
        with torch.no_grad():
            pred = self.model_(X).squeeze(1).numpy()
        return pred * self.y_std_ + self.y_mean_