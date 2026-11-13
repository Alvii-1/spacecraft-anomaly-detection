import numpy as np
from windows import make_windows
from linear_ar import to_features, fit_ridge, load_channel, run_channel
from threshold_check import build_errors_inputs

def sanity_check():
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

    # y_hat, y_hat_q, y_te, lam, mse_b, mse_p, wts, q, s = ridge_regression_channels("M-1", w=30)
    # print("s:", s)
    # print("max err <= s/2:", np.max(np.abs(wts[:-1] - dequantize(q, s))) <= s / 2)
    # print("frac zero:", np.mean(q == 0))
    # print("MSE fp32:", np.mean((y_hat   - y_te[:, 0])**2))
    # print("MSE int8:", np.mean((y_hat_q - y_te[:, 0])**2))
    # print("telemetry nonzero:", np.count_nonzero(q[::55]), "of 30")''
    return