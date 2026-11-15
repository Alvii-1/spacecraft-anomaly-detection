import numpy as np
import pandas as pd
import torch
import copy
import ast
from torch import nn
from linear_ar import split_train, scoring_helper_P_R_F1
from windows import make_windows
from torch.utils.data import TensorDataset, DataLoader
from threshold_check import run_channel, build_errors_inputs, score
from quant import quantize_int8, dequantize
from mem_use import mem_check_CNN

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

def train_CNN(fit_feats, fit_truths, val_feats, val_truths, seed):
    torch.manual_seed(seed) # fixed seed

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
    best_val, best_state, bad_epochs, best_epoch = float("inf"), None, 0, 0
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
        # print(epoch, loss.item(), val_mse.item()) # prints only for final batch

        # For early stopping due to excessive bad epochs
        if best_val > val_mse: # before was best_val -0.0003 > val_mse:
            best_val, best_state, bad_epochs, best_epoch = val_mse, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            bad_epochs += 1
            if bad_epochs >= 10:
                break

    model.load_state_dict(best_state)

    return model, best_val.item(), best_epoch

def predict_and_score(model, te_feats, te_truths, chan_id, labels, run_id):

    # Setup test set
    last_te = te_feats[:, -1, 0]
    te_feats_adjust = torch.from_numpy(te_feats).float().permute(0, 2, 1)
    model.eval()

    # Prediction
    with torch.no_grad():
        change = model(te_feats_adjust).squeeze(1).numpy() # predicted change as (N,)
    predicted = change + last_te

    # Prepare input for Hundman's anomaly thresholding, their code is used to deicde what
    # exactly counts as an anomaly (the threshold a data point becomes an anomaly at)
    config, chan = build_errors_inputs(predicted, te_truths, chan_id)
    detected = run_channel(config, chan, run_id)

    # Now score the detections into True Positive (tp), False Positives (fp), and False Negatives (fn)
    tp, fp, fn = score(detected, labels) 


    return tp, fp, fn


def single_channel_run(chan_id, msl, seed):

    row = msl[msl["chan_id"] == chan_id].iloc[0]        # Curr channels row in the anomaly table
    labels = ast.literal_eval(row["anomaly_sequences"]) # NASA's labeled real anomalies

    # Load M-1, get the target, and split its training set into
    # First 80% of time steps in training data = fit, last 20% as validation
    tr_feats, te_feats, tr_truths, te_truths = load_3D_channel(chan_id)

    # print(tr_feats.shape)
    last_tr = tr_feats[:, -1, 0]
    target = tr_truths[:, 0] - last_tr
    fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

    # Call the training loop
    model, best_val, best_epoch = train_CNN(fit_feats, fit_truths, val_feats, val_truths, seed)

    # Deep copy of model for INT8 weight precision
    quantized_model = copy.deepcopy(model)
    frac_ws_quant_0 = {}

    # Call the function to quantize / record quantization scale
    with torch.no_grad():
        for name, weight in quantized_model.named_parameters():
            if name.endswith("weight"):
                int8_weight, scale = quantize_int8(weight.detach().numpy())
                frac_ws_quant_0[name] = (int8_weight == 0).mean()
                weight.copy_(torch.from_numpy(dequantize(int8_weight, scale)))

    # Setup run IDs
    run_id_nonqt = f"cnn_delta_seed_{seed}_final"
    run_id_quant = f"cnn_delta_seed_{seed}_final_int8"

    # Get detection stats for the seed on the FP32 and INT* precisions & output results
    tp, fp, fn    = predict_and_score(model, te_feats, te_truths, chan_id, labels, run_id_nonqt)
    tpq, fpq, fnq = predict_and_score(quantized_model, te_feats, te_truths, chan_id, labels, run_id_quant)
    
    print(
        chan_id, 
        "Best MSE:", best_val, 
        "BEST EPOCH:", best_epoch, 
        "FP32", tp, fp, fn,
        "INT8", tpq, fpq, fnq,
        "ZEROS", {k: round(float(v), 2) for k, v in frac_ws_quant_0.items()}
    )

    return tp, fp, fn, tpq, fpq, fnq, best_val

def persistence_score(te_feats, te_truths, chan_id, labels):
    predicted = te_feats[:, -1, 0]                      # no model: copy the last value
    config, chan = build_errors_inputs(predicted, te_truths, chan_id)
    detected = run_channel(config, chan, "persistence")
    return score(detected, labels)


def main():
     # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()

    # Verify memory usage should drop to 1/4 of original
    fp32_b, int8_b = mem_check_CNN(CNN())
    print("Memory FP32:", fp32_b, "B | INT8:", int8_b, "B | ratio:", round(fp32_b / int8_b, 2))

    # Persistence baseline: no model, predict the last value
    p_tp, p_fp, p_fn = 0, 0, 0
    for chan_id in channels:
        row = msl[msl["chan_id"] == chan_id].iloc[0]
        labels = ast.literal_eval(row["anomaly_sequences"])
        tr_feats, te_feats, tr_truths, te_truths = load_3D_channel(chan_id)

        tp, fp, fn = persistence_score(te_feats, te_truths, chan_id, labels)
        print(chan_id, "PERSISTENCE", tp, fp, fn)
        p_tp += tp
        p_fp += fp
        p_fn += fn

    print("PERSISTENCE:")
    scoring_helper_P_R_F1(p_tp, p_fp, p_fn)

    # Full 27 channel run
    seeds = [0, 1, 2]
    for seed in seeds:
        print(f" ---------- Seed {seed} ---------- ")
        # keep a running total of true positives, false negatives & false positives for reg and quant
        tot_tp = 0
        tot_fn = 0
        tot_fp = 0

        totq_tp = 0
        totq_fn = 0
        totq_fp = 0

        for chan_id in channels:

            # Scoring run for all 27 channels without quantization
            tp, fp, fn, tpq, fpq, fnq, val = single_channel_run(chan_id, msl, seed)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn

            totq_tp += tpq
            totq_fn += fnq
            totq_fp += fpq

        print("FP32:")
        scoring_helper_P_R_F1(tot_tp, tot_fp, tot_fn)

        print("INT8:")
        scoring_helper_P_R_F1(totq_tp, totq_fp, totq_fn)


if __name__ == "__main__":
    main()