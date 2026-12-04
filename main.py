import numpy as np
import matplotlib.pyplot as plt
import scipy
import corner
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import MLP
from MLP import logits_of, DenseNet, fit
import os
import sys




def mag_to_fnu(mag):
    return 10**((8.9-mag)/2.5)*1e9#Units of nJy

def wave_obs(wave, redshift):
    return wave*(1+redshift)

INST = sys.argv[1]
if INST == None:
    print("No argument handed --> Setting JWST as default....\n")
    INST = "JWST"
#INST = "Roman"
if INST=="JWST":
    data = np.genfromtxt("data_JWST.txt")
elif INST=="Roman":
    data = np.genfromtxt("data_Roman.txt")

### Generating data with same initial but with different values for the Gaussian random noise for 10 times.
redshift = list(data[:,0])*10; pop = list(data[:,1])*10; mags = list(data[:,2:])*10
redshift = np.array(redshift); pop = np.array(pop); mags = np.array(mags)


f_nu = mag_to_fnu(mags)


if INST=="JWST":
    filter_names = ["jwst_f090w", "jwst_f115w", "jwst_f150w", "jwst_f200w", "jwst_f277w", "jwst_f335m", "jwst_f356w", "jwst_f410m", "jwst_f444w"]
    mag_det = np.array([28.58, 28.83, 28.87, 28.91, 29.10, 28.51, 29.01, 28.39, 28.61])#np.ones(len(filter_names))*27.0 #np.array([30.85, 30.87, 30.77, 30.82, 30.82, 30.77, 30.07, 30.68, 29.24])
elif INST=="Roman":
    filter_names = ["roman_wfi_f062", "roman_wfi_f087", "roman_wfi_f106", "roman_wfi_f129", "roman_wfi_f146", "roman_wfi_f158", "roman_wfi_f184", "roman_wfi_f213"]
    mag_det = np.ones(len(filter_names))*27.5# Roman with 1h exposure

sensitivity = mag_to_fnu(mag_det)
print("The Sensitivity of the Instrument is", sensitivity)
sigma = sensitivity/5


rng = np.random.default_rng(23)

for i in range(len(f_nu)):
    noise = rng.normal(scale = sigma)
    f_nu_with_noise = f_nu + noise

torch.manual_seed(500)
mlp = DenseNet(len(filter_names))


X = f_nu_with_noise #np.column_stack((redshift, f_nu_with_noise))
print(X.min())
probs = np.ones((len(X), 2))
X = torch.tensor(X, dtype=torch.float); Y = torch.tensor(pop, dtype=torch.float)
means = X.mean(axis = 0);std = X.std(axis = 0)
##Whitening the data
X = (X-means)/std
print(means, std)

n = len(Y)
print(n)
# shuffle the data and split 60/20/20
perm = np.random.default_rng(10).permutation(n)
i_tr, i_va, i_te = perm[:int(0.6 * n)], perm[int(0.6 * n):int(0.8 * n)], perm[int(0.8 * n):]

print("Starting the training!!!!\n")
hist, ep = fit(mlp, X, Y, i_tr, i_va, F.binary_cross_entropy_with_logits)

fig1 = plt.figure(figsize = (6, 4))
plt.plot(hist[:,0], color = "black", label = "Train")
plt.plot(hist[:,1], color = "red", label = "Validation")
plt.legend()
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.tight_layout()
fig1.savefig("loss_function%s.png"%INST)

logits = logits_of(mlp, X[i_te])
# apply softmax
soft_max = torch.sigmoid(logits).numpy()


num_thres = 1000
threshold = np.linspace(0, 1, num_thres)

tp_t = np.zeros(num_thres)
fp_f = np.zeros(num_thres)

true = Y[i_te].detach().numpy()
#print(np.shape(true))
true_pos = np.sum(true); true_neg = len(true)-true_pos
#print(true_pos, true_neg)
for i in range(len(threshold)):
    tp = np.sum((soft_max >= threshold[i]) & (true==1))
    fp = np.sum((soft_max >= threshold[i]) & (true==0))
    #print(tp, fp)
    tp_t[i] = float(tp)/float(true_pos)
    fp_f[i] = float(fp)/float(true_neg)


import matplotlib.colors as colors

fig, ax = plt.subplots(figsize = (10,6))
p_th = np.linspace(0, 1, 1000)
cmap = plt.cm.viridis
norm = colors.Normalize(vmin=0, vmax=1)
for i in range(len(p_th)):
    line_color = cmap(norm(p_th[i]))
    ax.scatter(fp_f[i], tp_t[i], s= 50, color = line_color)#, edgecolor = "black")
idx = np.argmin(np.abs(p_th - 0.5))
idx2 = np.argmin(np.abs(p_th - 0.3))
idx3 = np.argmin(np.abs(p_th - 0.2))
ax.scatter(fp_f[idx], tp_t[idx], s= 50, marker = "x", color = "red", label = r"$p_{\rm th} = 0.5$")#, edgecolor = "black")
ax.scatter(fp_f[idx2], tp_t[idx2], s= 50, marker = "x", color = "magenta", label = r"$p_{\rm th} = 0.3$")
ax.scatter(fp_f[idx3], tp_t[idx3], s= 50, marker = "x", color = "cyan", label = r"$p_{\rm th} = 0.2$")
ax.plot(fp_f, tp_t, color = "black", zorder = -1, alpha = 0.3)
ax.legend()
ax.set_xlabel("FPR", fontsize = 20)
ax.set_ylabel("TPR", fontsize = 20)
ax.tick_params("both",labelsize=15)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # Dummy array required for older matplotlib versions
cbar = fig.colorbar(sm, ax=ax)
#cbar.tick_params("both", labelsize = 15)
cbar.set_label(r'$p_{\rm th}$', fontsize = 15)
#ax.set_xlim(-0.001, 0.01)
#ax.set_ylim(0.95, 1.01)
plt.tight_layout()
fig.savefig("ROC_%s.png"%INST)

matrix = np.zeros((2,2), dtype="int")
p_th = 0.30
for i in range(2):
    for j in range(2):
        if i ==0:
            matrix[i, j] = int(len(np.where((soft_max >p_th) & (true==j))[0]))
        else:
            matrix[i, j] = int(len(np.where((soft_max <p_th) & (true==j))[0]))
print(matrix)
matrix.transpose()
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import seaborn as sns
fig2 = plt.figure()
sns.heatmap(
    matrix,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Pop II', 'Pop III'],
    yticklabels=['Pop III', 'Pop II'],
)
print(matrix)
plt.xlabel("True", fontsize = 20)
plt.ylabel("Predicted", fontsize = 20)
plt.tight_layout()
fig2.savefig("Matrix.png")



print("Finallizing and save the model...")
torch.save(mlp.state_dict(), "best_model_%s.pt"%INST)
print("All done")
