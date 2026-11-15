import pandas as pd
import numpy as np
import ast
from windows import make_windows
from threshold_check import build_errors_inputs, run_channel, score
from quant import quantize_int8, dequantize
from mem_use import mem_check

# This file handles solely the ridge regression linear model and its quantization testing

def to_features(windowed_data, prev_steps):
    '''
    Parameters # ---------- #
    windowed_data:  The data after calling make_windows() on it. It appears in the form
                    (windows, rows/win, cols/row), for M-1 test, (2017, 250, 55)
    prev_steps:     The designated look-back window for the regression

    Function # ---------- #
    The goal of this function is to just flatten the data from 3D to 2D and append a 
    bias term to the end. This sets up the data for the linear ridge model.

    (1) Adjust the data look-back window from 250 to prev_steps (2017, prev_steps, 55)
    (2) Flatten the data from (wins, rows/win, cols/row) to (wins, rows*cols) because the
        linear model requires a 2D input for the predictions, y = row * weights
        on M-1 test, this becomes (2017, prev_steps * 55)
    (3) Append a column of 1s to the end of the data. When this term is multiplied by a 
        weight, the weight becomes the bias term. Shape of data is at the end 
        (windows, prev_steps * cols + 1) in terms of size (on M-1 test, 2017, 1651)

    Returns # ---------- #
    bias_adjusted_data: the final outcome of the sequence 1-3 above
    '''
    limit_data        = windowed_data[:, -prev_steps:, :]                         # 1
    flat_data         = limit_data.reshape(limit_data.shape[0], -1)               # 2    
    bias_adjust_data  = np.hstack([flat_data, np.ones((flat_data.shape[0], 1))])  # 3 

    return bias_adjust_data

def fit_ridge(feats_mat, truths, lam):
    '''
    Parameters # ---------- #
    feats_mat: Features, shape (rows, prev_steps * 55 + 1) output of to_features()
               Rows = 1559 (fit split) or 1949 (all train 2209 - 250 - 10) on M-1           
    truths:    True next telemetry value per row of feats_mat, shape (rows,)
    lam:       The current penalty strength for bigger weights
               0 = plain least squares, bigger = smaller weights enforced, bias not penalized

    Function # ---------- #
    We want to solve for the weights that best fit the data at a fixed lambda, where the 
    lambda penzlizes the large weights
    
    (1) Create the identity matrix of size of the feature matrix's columns^2
    (2) Set final diagonal entry (-1, -1) to 0 so the bias is not penalized, only weights
    (3) Transpose F, multiply by F, and add the lambda identity matrix
    (4) Transpose F, multiply by the true targets y
    (5) Solve the system of equations created by (3) and (4) as the result weights

    Returns # ---------- #
    weights: shape of (prev_steps * 55 + 1,) last entry is the bias
    '''
    # (FTF + lam*Id) @ w = FTy   ->   lhs @ w = rhs
    feats_trans = feats_mat.T # get the transpose of F

    id_mat = np.eye(feats_mat.shape[1])          # 1
    id_mat[-1, -1] = 0                           # 2
    lhs = feats_trans @ feats_mat + lam * id_mat # 3
    rhs = feats_trans @ truths                   # 4
    weights = np.linalg.solve(lhs, rhs)          # 5

    return weights

def load_channel(chan_id, prev_steps = 30):
    '''
    Parameters # ---------- #
    chan_id:    The current channel ID of the data channel being run (e.g. "M-1")
    prev_steps: The current look-back window, num of most recent steps per window (30/50)

    Function: # ---------- #
    Just loads the data from the chan_id, creates the windows with make_windows(), and 
    then flattens using to_features()
    (1) Get the file path strings for each train/test set of the channel ID
    (2) Make windows based on the test and train data sets after loading via numpy
    (3) Call to_features() to flatten the data to its 2D representation

    Returns: # ---------- #
    test/train data sets and true values to compare against later
    '''
    data_te = "data/test/"  + chan_id + ".npy"                # (1)
    data_tr = "data/train/" + chan_id + ".npy"
    
    train_set, train_truths = make_windows(np.load(data_tr))  # (2)
    test_set,  test_truths  = make_windows(np.load(data_te))

    train_feats = to_features(train_set, prev_steps)          # (3)
    test_feats  = to_features(test_set,  prev_steps)

    return train_feats, test_feats, train_truths, test_truths

def split_train(features, target, val_frac = 0.2):
    '''
    Parameters # ---------- #
    features: 2D feature matrix of a data set           (N, 1651) on M-1
    target:   Ground truth values for each row of data  (N,)

    Function # ---------- #
    The goal here is to split the training feature matrix and its associated ground
    truths by time, 80% to fit weights, 20% to validation (choose lambda later). We
    split by time because the windows overlap so a random split would leak near-copies
    into the validation set.

    (1) Find the index where the validation set starts (N-round(0.2*N))
    (2) Conduct the slice using those points on the total training set

    Returns # ---------- #
    the features set and truths of the validation and training portions
    fit_feats (1559, 1651), fit_truths (1559,), val_feats (390, 1651), val_truths (390,) on M-1
    '''
    num_tr_windows = features.shape[0]          # 1 (block)
    num_val_rows = round(val_frac * num_tr_windows)
    val_start = num_tr_windows - num_val_rows

    fit_truths = target[:val_start]             # 2 (block)
    val_truths = target[val_start:]
    fit_feats  = features[:val_start]
    val_feats  = features[val_start:]

    return fit_feats, fit_truths, val_feats, val_truths

def choose_lambda(fit_feats, fit_truths, val_feats, val_truths):
    '''
    Parameters # ---------- #
    fit_feats:   2D feature matrix of the first 80% time steps of the training set (N*0.8, 1651) on M-1
    fit_truths:  Ground truth values for each row of data in the features matrix (N*0.8,)
    val_feats:   2D feature matrix of the last 20% time steps of the training set (N*0.2, 1651) on M-1
    val_truths:  Ground truth values for each row of data in the features matrix (N*0.2,)

    Function # ---------- #
    The goal of this function is to calculate weights using different lambdas to see which lambda
    value out of the logspace 1e-4 to 1e3 minimizes the MSE on the validation features set

    (1) For each lambda value in the log space, calculate the weights via fit_ridge and fit
        them on the 80% fit split, and predict the final 20% validation split
    (2) Uses np.argmin to isolate the lowest MSE index from the mses list and use that 
        in the lambdas list and MSEs list to get the associated lambda/MSE value

    -> DOES NOT RETURN WEIGHTS!!! The caller function refits weights again with lam_best later
    
    Returns # ---------- #
    lam_best (float) minimizes the MSE and the MSE value corresponding to that lambda 
    '''
    mses = []
    lams = np.logspace(-4, 3, 8)

    for lam in lams:                                        # 1 (loop)
        weights = fit_ridge(fit_feats, fit_truths, lam)
        prediction = val_feats @ weights
        mse = np.mean((prediction - val_truths)**2)
        mses.append(mse)

    best = np.argmin(mses)                                  # 2 (block)
    lam_best = lams[best]
    mse_best = mses[best]

    return lam_best, mse_best

def quantize_weights(test_features, weights):
    '''
    Parameters # ---------- #
    test_features: The test features set, shape of (2017, 1651) on M-1
    weights:       The weights that minimzie MSE with the best lambda value

    Function # ---------- #
    Quantizes all of the weights to int8 precision, except for the bias. It
    uses a helper function in quant.py to conduct the quantization/dequantization
    (1) Call qautnize_int8 with the weights and get back the int8 versions and the scale that 
        would convert the quantized weights back to the real weights
    (2) Rebuild the new weights in the ridge regression with the float bias re-attached
    (3) Run the prediction again with the now-quantized weights

    Returns # ---------- #
    The predictions from the quantized weights, and the quantized weights
    '''
    int8_weights, scale = quantize_int8(weights[:-1])                       # 1
    weights_quant = np.append(dequantize(int8_weights, scale), weights[-1]) # 2
    quant_pred  = test_features @ weights_quant                             # 3

    return quant_pred, int8_weights

def ridge_regression(tr_feats, target, prev_steps = 30, delta = False):
    '''
    Parameters # ---------- #
    tr_feats:   The training set feature matrix
    target:     The list of prediction targets from a feature matrix
    prev_steps: The current look-back window, num of most recent steps per window (30/50)

    Function # ---------- #
    This function runs the ridge regression. It is used to isolate lambda values and weights

    (1) The split_train fn splits the training set, first 80% time stamps are the fit split, 
        last 20% are validation
    (2) Set up a persistent baseline as a reference to check if the ridge model learns something
        besides just copying the previous value
    (3) The choose_lambda function chooses an optimal lambda value and MSE corresponding
    (4) The weights are recalculated using the optimal lambda with the fit_ridge fn
        
    Returns # ---------- #
    weights:  The minimized weights that create the optimal MSE
    lam_best: The lambda value that minimizes validation MSE
    mse_best: The lowest MSE value from the result MSEs of the validation set
    mse_pers: The persistent baseline MSE values
    '''
    fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

    # persistent baseline: next = last
    pred_pers = 0 if delta else val_feats[:, (prev_steps - 1) * 55]
    mse_pers = np.mean((pred_pers - val_truths)**2)

    # get best lambda and mse, re-fit the weights using that new lambda
    lam_best, mse_best = choose_lambda(fit_feats, fit_truths, val_feats, val_truths)
    weights = fit_ridge(tr_feats, target, lam_best)
   
    return weights, lam_best, mse_best, mse_pers

def scoring_helper_P_R_F1(tp, fp, fn, int8 = False):
    # Just helps with scoring logic, precision, recall, and F1
    P_score = tp / (tp + fp)
    R_score = tp / (tp + fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    if (int8): print("\nINT8")
    print("True Positives:", tp, "\nFalse Positives:", fp, "\nFalse Negatives:", fn)
    print("\nP:", P_score, "\nR:", R_score, "\nF1:", F1_score, "\n")

def main():
    # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()

    # keep a running total of true positives, false negatives & false positives for reg and quant
    tot_tp = 0
    tot_fn = 0
    tot_fp = 0
    totq_tp = 0
    totq_fn = 0
    totq_fp = 0

    prev_steps = 30
    delta = False
    tag = f"ridge_w{prev_steps}" + ("_delta" if delta else "")

    for chan_id in channels:
        row = msl[msl["chan_id"] == chan_id].iloc[0]        # Curr channels row in the anomaly table
        labels = ast.literal_eval(row["anomaly_sequences"]) # NASA's labeled real anomalies

        # Load data, get the targets
        tr_feats, te_feats, tr_truths, te_truths = load_channel(chan_id, prev_steps = prev_steps)
        last_tr = tr_feats[:, (prev_steps - 1) * 55]
        last_te = te_feats[:, (prev_steps - 1) * 55]
        target = tr_truths[:, 0] - last_tr if delta else tr_truths[:, 0]

        # Get the optimal weights, do the prediction, and get quantized prediction & weights
        weights, lam_best, mse_best, mse_pers = ridge_regression(tr_feats, target, prev_steps = prev_steps, delta = delta)
        predict = te_feats @ weights
        quant_predict, quant_weights = quantize_weights(te_feats, weights)

        if delta:
            predict = predict + last_te
            quant_predict = quant_predict + last_te

        # Prepare input for Hundman's anomaly thresholding, their code is used to deicde what
        # exactly counts as an anomaly (the threshold a data point becomes an anomaly at)
        config, chan = build_errors_inputs(predict, te_truths, chan_id)
        detected = run_channel(config, chan, tag)

        # Now score the detections into True Positive (tp), False Positives (fp), and False Negatives (fn)
        tp, fp, fn = score(detected, labels) 
        print(chan_id, lam_best, mse_best, mse_pers, tp, fp, fn)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

        # Same as above 2 blocks, but now for the quantized weight prediction
        config, chan = build_errors_inputs(quant_predict, te_truths, chan_id)
        detected = run_channel(config, chan, tag + "_INT8")

        tpq, fpq, fnq = score(detected, labels)
        print(chan_id, "int8", f"zero={np.mean(quant_weights == 0):.2f}", tpq, fpq, fnq)
        totq_tp += tpq
        totq_fp += fpq
        totq_fn += fnq

    # Check the memory usage is actually 1/4 (FP32 to INT8)
    # Every channel has 1651 weights so the last channel's arrays are represenatative
    mem_check(weights, quant_weights) 

    # Score
    scoring_helper_P_R_F1(tot_tp, tot_fp, tot_fn)
    scoring_helper_P_R_F1(totq_tp, totq_fp, totq_fn, True)

if __name__ == "__main__":
    main()