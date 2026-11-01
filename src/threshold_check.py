import numpy as np
import os
from telemanom_errors import Errors
from types import SimpleNamespace
from windows import make_windows


def verify_true_preds():

    # To ensure the y_hat and the test lengths match up via
    # the previously made make_windows function

    _, y_test = make_windows(np.load("data/test/M-6.npy")) 
    y_hat = np.load("data/hundman_ref/y_hat/M-6.npy")

    # 2017 = 2017 = 2277 - 260 (lookback + pred) so we're good
    # the predictions and the windows align
    print(len(y_hat), len(y_test))

    return y_hat, y_test

def build_errors_inputs(y_hat, y_test):

    # here we copy Hundmans config.yaml values while
    # we try to reproduce his result

    config = SimpleNamespace(
        batch_size = 70,
        window_size = 30,
        smoothing_perc = 0.05,
        l_s = 250,
        error_buffer = 100,
        p = 0.13    
    )

    chan = SimpleNamespace(
        id = "M-1",
        y_test = y_test,
        y_hat = y_hat
    )

    return config, chan

def main():

    # get y_hat and y_test and config and chan for connecting to Errors
    y_hat, y_test = verify_true_preds()
    config, chan = build_errors_inputs(y_hat, y_test)

    # creating a sub directory to store cross referenced checks to Hundmans errors
    # smoothed errors because we want a moving avg of errors
    run_id = "hundman_check"
    os.makedirs(f"data/{run_id}/smoothed_errors", exist_ok=True)

    # set up the judge and compute the errors for the entire test set
    errors = Errors(chan, config, run_id)

    # find anomalies 
    errors.process_batches(chan)

    # print the detected range that contains anomalies (start, end)
    # [] means nothing flagged like on M-1, for M-6 i see (1815, 2038) overlapping
    # the label [1850, 2030], for 1 true positive detection in 1 range
    print(errors.E_seq)

    


if __name__ == "__main__":
    main()