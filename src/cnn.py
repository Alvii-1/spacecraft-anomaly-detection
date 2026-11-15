import numpy as np
import pandas as pd
import torch
import copy
from torch import nn
from linear_ar import split_train
from windows import make_windows
from torch.utils.data import TensorDataset, DataLoader

# This file handles only the CNN model

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Conv1d(55, 16, kernel_size = 5),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Layer 2
            nn.Conv1d(16, 16, kernel_size = 5),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Flatten & Linear Model
            nn.Flatten(),
            nn.Linear(944, 1)
        )


    def forward(self, x):    # x : (N, cols = 55, prev_steps = 250)
        return self.net(x)   # # -> (N, 1) predicted next val per window

def load_3D_channel(chan_id):
    '''
    Parameters # ---------- #
    chan_id:    The current channel ID of the data channel being run (e.g. "M-1")

    Function: # ---------- #
    Just loads the data from the chan_id, creates the windows with make_windows()
    (1) Get the file path strings for each train/test set of the channel ID
    (2) Make windows based on the test and train data sets after loading via numpy

    Returns: # ---------- #
    test/train data sets and true values to compare against later
    '''
    data_te = "data/test/"  + chan_id + ".npy"                # (1)
    data_tr = "data/train/" + chan_id + ".npy"
    
    train_set, train_truths = make_windows(np.load(data_tr))  # (2)
    test_set,  test_truths  = make_windows(np.load(data_te))

    return train_set, test_set, train_truths, test_truths


def single_channel_run(chan_id):
    prev_steps = 250

    # Load M-1, get the target, and split its training set into
    # First 80% of time steps in training data = fit, last 20% as validation
    tr_feats, te_feats, tr_truths, te_truths = load_3D_channel(chan_id)

    print(tr_feats.shape)
    target = tr_truths[:, 0]
    fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

    # Convert fit data from FP64 to FP 32, and convert the data organization in the set
    # from (N, 250, 55) to (N, 55, 250) because PyTorch wants the cols first
    X_t = torch.from_numpy(fit_feats).float().permute(0, 2, 1)

    model = CNN()
    with torch.no_grad():
        out = model(X_t)

    print(out.shape, sum(p.numel() for p in model.parameters()))

def main():
     # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()

    # Single channel run
    single_channel_run("M-1")

    # TODO main 27 channel run


if __name__ == "__main__":
    main()