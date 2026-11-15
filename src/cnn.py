import numpy as np
import pandas as pd
import torch
import copy
from torch import nn
from linear_ar import split_train
from windows import make_windows
from torch.utils.data import TensorDataset, DataLoader
from threshold_check import run_channel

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

def train_CNN(fit_feats, fit_truths, val_feats, val_truths):
    torch.manual_seed(0) # fixed seed

    # Create the tensors for each set, the fit and val sets
    # Change precision from FP64 to FP32 (numpy stores 64, torch wants 32)
    # Change the order of the cols / prev steps (N, 250, 55) to (N, 55, 250)
    fit_feats_tensor = torch.from_numpy(fit_feats).float().permute(0, 2, 1)
    val_feats_tensor = torch.from_numpy(val_feats).float().permute(0, 2, 1)

    # Do the same as above for the truth sets but instead of changing order of 
    # the cols / prev steps, we match its shape to the model output (N, 1)
    fit_truths_tensor = torch.from_numpy(fit_truths).float().unsqueeze(1)
    val_truths_tensor = torch.from_numpy(val_truths).float().unsqueeze(1)

    # load the shuffled set in batches of 64 training windows per training loop
    loader = DataLoader(TensorDataset(fit_feats_tensor, fit_truths_tensor), batch_size = 64, shuffle = True)

    # Build model
    model = CNN()

    # Set up loss function and gradient calculation
    loss_fn = nn.MSELoss()       # MSE loss

    opt = torch.optim.Adam(model.parameters(), lr =  1e-3)  # w <- w - eta * gradient, the weight gets its own step size

    # Training loop
    best_val, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(35):
        model.train()
        for fit_inputs, fittruths in loader:
            opt.zero_grad()                                 # clear old gradient so as to not accumulate (is default behavior)
            loss = loss_fn(model(fit_inputs), fittruths)    # Calculate loss on fit set inputs to fit set truths
            loss.backward()                                 # Find direction to push
            opt.step()                                      # nudge the weights 

        model.eval()
        with torch.no_grad():
            val_mse = loss_fn(model(val_feats_tensor), val_truths_tensor) # compute loss on the validation set now
        print(epoch, loss.item(), val_mse.item()) # prints only for final batch

        # For early stopping due to excessive bad epochs
        if best_val - 0.0003 > val_mse:
            best_val, best_state, bad_epochs = val_mse, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= 10:
                break

    model.load_state_dict(best_state)

    return model, best_val.item()


def single_channel_run(chan_id):
    prev_steps = 250

    # Load M-1, get the target, and split its training set into
    # First 80% of time steps in training data = fit, last 20% as validation
    tr_feats, te_feats, tr_truths, te_truths = load_3D_channel(chan_id)

    print(tr_feats.shape)
    last_tr = tr_feats[:, -1, 0]
    target = tr_truths[:, 0] - last_tr
    fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

    # Convert fit data from FP64 to FP 32, and convert the data organization in the set
    # from (N, 250, 55) to (N, 55, 250) because PyTorch wants the cols first
    X_t = torch.from_numpy(fit_feats).float().permute(0, 2, 1)

    model = CNN()
    with torch.no_grad():
        out = model(X_t)

    print(out.shape, sum(p.numel() for p in model.parameters()))

    # Call the training loop
    model, best_val = train_CNN(fit_feats, fit_truths, val_feats, val_truths)
    print(chan_id, best_val)

def main():
     # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()
    prev_steps = 250

    # Single channel run
    # single_channel_run("M-1")

    # TODO main 27 channel run

    for chan_id in channels:
        tr_feats, te_feats, tr_truths, te_truths = load_3D_channel(chan_id)

        last_tr = tr_feats[:, -1, 0]
        target = tr_truths[:, 0] - last_tr
        fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

        model, best_val = train_CNN(fit_feats, fit_truths, val_feats, val_truths)



if __name__ == "__main__":
    main()