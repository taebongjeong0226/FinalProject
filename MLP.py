import os
import copy
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from torch.utils.data import TensorDataset, DataLoader

def logits_of(model, x):
    # get logits --- model(x) --- in eval mode. 
    model.eval()
    with torch.no_grad():
        return model(x)

num_filter_jwst = 9; num_filter_roman = 8

class DenseNet(nn.Module):
    def __init__(self, num_fit, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), 
                                 nn.Linear(num_fit, hidden), 
                                 nn.ReLU(),
                                 nn.Linear(hidden, hidden), 
                                 nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)

mpl = DenseNet(num_filter_jwst)

def fit(model, X, Y, train_idx, val_idx, loss_fn, epochs=1000, lr=1e-3, patience=50, batch=64, seed=1):
    '''Train `model` with Adam + minibatches + early stopping on validation loss.
    Leaves the best weights loaded.'''
    torch.manual_seed(seed)
    np.random.seed(seed)
    #train_idx = np.asarray(train_idx)
    train_idx = np.asarray(train_idx).astype(np.int64)
    val_idx = np.asarray(val_idx).astype(np.int64)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, best_epoch, history = np.inf, None, 0, []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_idx)).numpy()
        train_loss = 0.0
        for k in range(0, len(train_idx), batch):
            j = train_idx[order[k:k + batch]]
            xb = X[j]
            loss = loss_fn(model(xb), Y[j])
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss += loss.item() * len(j)
        train_loss /= len(train_idx)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X[val_idx]), Y[val_idx]).item()
        history.append((train_loss, val_loss))

        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
        print("   --> %d epoch finished"%epoch, end="\r", flush=True)
    model.load_state_dict(best_state)
    return np.array(history), best_epoch
