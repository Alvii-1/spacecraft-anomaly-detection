# This file only handles the linear model
import pandas as pd
import numpy as np
import ast
from windows import make_windows
from threshold_check import build_errors_inputs, run_channel, score
from quant import quantize_int8, dequantize

# keep the overall data window X and the last w steps 
def to_features(X, w):

    # X.shape is example : (2017, 250, 55)  
    # need to flatten each window to one row and add a col of ones at end
    # linear models needs just one flat vect per samp, 1s lets model learn const offset
    
    X = X[:, -w:, :]
    X = X.reshape(X.shape[0], -1)
    X = np.hstack([X, np.ones((X.shape[0], 1))])

    return X

def fit_ridge(F, y, lam):
    # need to pick weights minimizing prediction error plus a penality on weight size
    '''
    F = features (1559, 1651), one row per window
    y = targets  (1559,) the next telem value
    w = weights  ) 1651, ) one per (step, feature) plus bias
    lam = penalty strength 0 is plain least squares, big means all weights pushed to 0
    I = identity matrix adds lambda to the diagonal of F F
    '''

    I = np.eye(F.shape[1])
    I[-1, -1] = 0
    A = F.T @ F + lam * I
    b = F.T @ y
    res = np.linalg.solve(A,b)

    return res

def run_ridge_channels(chan_id, w=30):

    data_te = "data/test/" + chan_id + ".npy"
    data_tr = "data/train/" + chan_id + ".npy"
    
    # using main's model for M-1, first verify the iwndow starts
    X_tr, y_tr = make_windows(np.load(data_tr))
    X_te, y_te = make_windows(np.load(data_te))

    # then flatten the shape with to_features
    F_tr = to_features(X_tr, w)
    F_te = to_features(X_te, w)

    # then add splits to choose lambda for shrinking weights correctly
    y1 = y_tr[:, 0]         # target
    N = F_tr.shape[0]       # total train windows
    n_val = round(0.2 * N)  # validation rows
    val_start = N - n_val   # slice to take out of target and flat train data
    y_fit = y1[:val_start]
    y_val = y1[val_start:]       
    F_fit = F_tr[:val_start]
    F_val = F_tr[val_start:]

    # persistent baseline: next = last
    y_pers = F_val[:, (w - 1) * 55]
    mse_pers = np.mean((y_pers - y_val)**2)

    # get the possible lambdas in a list
    mses = []
    lambdas = np.logspace(-4, 3, 8)

    for lam in lambdas: # get the MSE per lambda
        wts = fit_ridge(F_fit, y_fit, lam)
        pred = F_val @ wts
        mse = np.mean((pred - y_val)**2)
        mses.append(mse)

    best = np.argmin(mses)    # get the best MSE and lambda associated to it
    lam_best = lambdas[best]
    mse_best = mses[best]
    wts = fit_ridge(F_tr, y1, lam_best)
    y_hat = F_te @ wts

    # --------------- int8 : quantize all weights except the final entry (bias) --------------- #
    q, s = quantize_int8(wts[:-1])
    wts_q = np.append(dequantize(q, s), wts[-1])
    y_hat_q = F_te @ wts_q

    return y_hat, y_hat_q, y_te, lam_best, mse_best, mse_pers, wts, q, s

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
    #print(np.array_equal(F_tr[0, :55], X_tr[0, 220, :]))     # should both print True
    #print(np.array_equal(F_te[0, -56:-1], X_te[0, 249, :]))  # ^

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

    # --------------- # --------------- #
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

        y_hat, y_hat_q, y_test, lam_best, mse_best, mse_pers, wts, q, s = run_ridge_channels(chan_id, w=30)
        
        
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


    print("\nTrue Positives:", tot_tp)
    print("False Positives:", tot_fp)
    print("False Negatives:", tot_fn)

    P_score = tot_tp / (tot_tp + tot_fp)
    R_score = tot_tp / (tot_tp + tot_fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    print("\nP:", P_score)
    print("R:", R_score)
    print("F1:", F1_score)

    print("\nTrue Positives INT8:", totq_tp)
    print("False Positives INT8:", totq_fp)
    print("False Negatives INT8:", totq_fn)

    P_score = totq_tp / (totq_tp + totq_fp)
    R_score = totq_tp / (totq_tp + totq_fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    print("\nP INT8:", P_score)
    print("R INT8:", R_score)
    print("F1 INT8:", F1_score)



if __name__ == "__main__":
    main()