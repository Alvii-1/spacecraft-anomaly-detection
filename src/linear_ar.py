import pandas as pd
import numpy as np
import ast

from windows import make_windows
from threshold_check import build_errors_inputs, run_channel, score
from quant import quantize_int8, dequantize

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

def load_channel(chan_id, prev_steps):
    '''
    Parameters # ---------- #
    chan_id:    The current channel ID of the data channel being run (e.g. "M-1")
    prev_steps: The current look-back window, num of most recent steps per window (30/50)

    Function: # ---------- #
    Just loads the data from the chan_id, creates the windows with to_windows(), and 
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
    test_features: The test features set, shape of (2209, 1651) on M-1
    weights:       The weights that minimzie MSE with the best lambda value

    Function # ---------- #
    Quantizes all of the weights to int8 precision, except for the bias. It
    uses a helper function in quant.py to conduct the quantization/dequantization
    (1) Call qautnize_int8 with the weights and get back the int8 versions and the scale that 
        would convert the quantized weights back to the real weights
    (2) Rebuild the new weights in the ridge regression with the float bias re-attached
    (3) Run the prediction again with the now-quantized weights

    Returns # ---------- #
    The ground truths from the quantized weights, and the quantized weights
    '''

    int8_weights, scale = quantize_int8(weights[:-1])                       # 1
    weights_quant = np.append(dequantize(int8_weights, scale), weights[-1]) # 2
    truths_quant  = test_features @ weights_quant                           # 3

    return truths_quant, weights_quant, int8_weights

def run_ridge_channels(chan_id, prev_steps = 30):
    '''
    Parameters # ---------- #
    chan_id:    The current channel ID of the data channel being run (e.g. "M-1")
    prev_steps: The current look-back window, num of most recent steps per window (30/50)

    Function # ---------- #



    Returns # ---------- #
    '''

    tr_feats, te_feats, tr_truths, te_truths = load_channel(chan_id, prev_steps)
    target = tr_truths[:, 0]

    fit_feats, fit_truths, val_feats, val_truths = split_train(tr_feats, target)

    # persistent baseline: next = last
    truths_pers = val_feats[:, (prev_steps - 1) * 55]
    mse_pers = np.mean((truths_pers - val_truths)**2)

    # get best lambda and mse, re-fit the weights using that new lambda
    lam_best, mse_best = choose_lambda(fit_feats, fit_truths, val_feats, val_truths)
    wts = fit_ridge(tr_feats, target, lam_best)
    y_hat = te_feats @ wts

    # int8 quantization of weights, skip quantizing the bias 
    y_hat_q, wts_q, q = quantize_weights(te_feats, wts)
    # q, s = quantize_int8(wts[:-1])
    # wts_q = np.append(dequantize(q, s), wts[-1])
    # y_hat_q = te_feats @ wts_q

    return y_hat, y_hat_q, te_truths, lam_best, mse_best, mse_pers, wts, q

def main():
    m1_train_data = np.load("data/train/M-1.npy")
    m1_test_data = np.load("data/test/M-1.npy")

    # --------------- # --------------- #
    # verify the window starts 
    X_tr, y_tr = make_windows(m1_train_data)
    X_te, y_te = make_windows(m1_test_data)
    #print(X_tr.shape, y_tr.shape) # expect (1949, 250, 55) (1949, 10)
    #print(X_te.shape, y_te.shape) # (2017, 250, 55) (2017, 10)

    # --------------- # --------------- #
    # test to_features flattening the shape of the inputs X_tr and X_te
    F_tr = to_features(X_tr, 30)
    F_te = to_features(X_te, 30)
    #print(F_tr.shape)
    #print(F_te.shape)
    print(np.array_equal(F_tr[0, :55], X_tr[0, 220, :]))     # should both print True
    print(np.array_equal(F_te[0, -56:-1], X_te[0, 249, :]))  # ^

    # --------------- # --------------- #
    # test to_ridge
    F = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
    y = np.array([2, 4, 6], dtype=float)
    print(fit_ridge(F, y, 0))   # expect [2. 0.]
    print(fit_ridge(F, y, 1))   # expect [1.333 1.333]


    F_tr, F_te, y_tr, y_te = load_channel("M-1", 30)
    print(F_tr.shape, F_te.shape, y_tr.shape, y_te.shape)
    # expect (1949, 1651) (2017, 1651) (1949, 10) (2017, 10)

    # --------------- # --------------- #
    # add splits to choose lambda for shrinking weights correctly
    y1 = y_tr[:,0]            # target
    N = F_tr.shape[0]         # total train windows
    n_val = round(0.2 * N)    # validation rows

    val_start = N - n_val        # slice to take out of the target and flattened train data
    y_fit = y1[:val_start]
    y_val = y1[val_start:]       
    F_fit = F_tr[:val_start]
    F_val = F_tr[val_start:]

    #print(F_fit.shape, F_val.shape, y_fit.shape, y_val.shape)

    # getting the ideal weights
    y_pers = F_val[:, 1595]
    mse_pers = np.mean((y_pers - y_val)**2)

    # set the log space in increments of 10 to properly measure lambda changes to MSE
    # 1e-4 to 1e3 to cover the extreme sizes of the data scale
    for lam in np.logspace(-4, 3, 8):
        w = fit_ridge(F_fit, y_fit, lam)
        pred = F_val @ w
        mse = np.mean((pred - y_val)**2)
        #print(lam, mse)

    #print(">> Persistent MSE:",mse_pers) # ridge beats persistence by 37 % (0.1157 − 0.0726) / 0.1157 ≈ 0.373
    ''' ^^^^^^^^^^
    lambda 10 has lowest MSE at 0.0726 from labdas 0.0001 to 1000
    therefore lambda 10 is the one to take, as it minimizes MSE
    0.0726 is 37% below persistence and the model has 37% less error
    the model leanrs something more than "repeat the last value"
    '''

    # --------------- # --------------- #
    # now refit across all trian rows
    w = fit_ridge(F_tr, y1, 10)
    y_hat = F_te @ w
    #print(y_hat.shape) # expect (2017, )    

    # now compare to Hundman's 
    #print(np.load("data/hundman_ref/y_hat/M-1.npy").shape) # expect same as above (2017, )

    # check scale (print the test MSE) should be approx 0.07 ish (actually is 0.047 ish)
    #print(np.mean((y_hat - y_te[:, 0])**2))
    #print(np.mean((np.load("data/hundman_ref/y_hat/M-1.npy") - y_te[:, 0])**2))

    #score M1 using the functions from threshold_check.py
    config, chan = build_errors_inputs(y_hat, y_te, "M-1")
    detected = run_channel(config, chan, run_id = "ridge_w30")
    labels = [[1110, 2250]] #Hardcoded FIX FOR 27 CHANNEL RUN
    #print(detected, score(detected, labels))
    '''
    [] (0, 0, 1) same miss as hundman's LSTM, but because both are 1-step ahead forecasters
    and they follow M-1's level shift instead of being surprised by it and the error never
    stays high for long enough to be flagged

    MSE measured how good the model predicted the signal but the F1 measures how it catches
    anomalies. On M-1 in this test the ridge predicted better but caught no more (both F1 are 0)
    while it reported it was better the F1 showed it was not really a better detector
    '''

    # y_hat, y_hat_q, y_te, lam, mse_b, mse_p, wts, q, s = run_ridge_channels("M-1", w=30)
    # print("s:", s)
    # print("max err <= s/2:", np.max(np.abs(wts[:-1] - dequantize(q, s))) <= s / 2)
    # print("frac zero:", np.mean(q == 0))
    # print("MSE fp32:", np.mean((y_hat   - y_te[:, 0])**2))
    # print("MSE int8:", np.mean((y_hat_q - y_te[:, 0])**2))
    # print("telemetry nonzero:", np.count_nonzero(q[::55]), "of 30")

    # --------------- # --------------- # ------------------------------------------------------------------
    # now do the linear run across all 27 channels 

    # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()
    # print(len(channels)) # correctly 27 for all MSL channel id's

    # keep a running total of true positives, false negatives & false positives
    tot_tp = 0
    tot_fn = 0
    tot_fp = 0

    totq_tp = 0
    totq_fn = 0
    totq_fp = 0

    for chan_id in channels:

        y_hat, y_hat_q, y_test, lam_best, mse_best, mse_pers, wts, q = run_ridge_channels(chan_id, prev_steps=30)
        
        
        config, chan = build_errors_inputs(y_hat, y_test, chan_id)
        detected = run_channel(config, chan, "ridge_w30")

        row = msl[msl["chan_id"] == chan_id].iloc[0]       
        labels = ast.literal_eval(row["anomaly_sequences"]) # what NASA labeled real

        tp, fp, fn = score(detected, labels) # score predicted against actual
        print(chan_id, lam_best, mse_best, mse_pers, tp, fp, fn)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

        config, chan = build_errors_inputs(y_hat_q, y_test, chan_id)
        detected = run_channel(config, chan, "ridge_w30_int8")

        tpq, fpq, fnq = score(detected, labels) # score predicted against actual
        print(chan_id, "int8", f"zero={np.mean(q == 0):.2f}", tpq, fpq, fnq)
        totq_tp += tpq
        totq_fp += fpq
        totq_fn += fnq

    mem_fp32 = wts.astype(np.float32).nbytes
    mem_int8 = q.nbytes + 4 + 4        # int8 weights + float32 bias + float32 scale
    print("mem fp32:", mem_fp32, "int8:", mem_int8)


    print("\nTrue Positives:", tot_tp, "\nFalse Positives:", tot_fp, "\nFalse Negatives:", tot_fn)

    P_score = tot_tp / (tot_tp + tot_fp)
    R_score = tot_tp / (tot_tp + tot_fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    print("\nP:", P_score)
    print("R:", R_score)
    print("F1:", F1_score)

    print("\nTrue Positives INT8:", totq_tp, "\nFalse Positives INT8:", totq_fp, "\nFalse Negatives INT8:", totq_fn)

    P_score = totq_tp / (totq_tp + totq_fp)
    R_score = totq_tp / (totq_tp + totq_fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    print("\nP INT8:", P_score, "\nR INT8:", R_score, "\nF1 INT8:", F1_score)



if __name__ == "__main__":
    main()