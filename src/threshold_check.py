import numpy as np
import os
import ast
import pandas as pd
from telemanom_errors import Errors
from types import SimpleNamespace
from windows import make_windows


def verify_true_preds(chan_id):

    # To ensure the y_hat and the test lengths match up via
    # the previously made make_windows function

    data_src_str = "data/test/" + chan_id + ".npy"
    hund_ref_str = "data/hundman_ref/y_hat/" + chan_id + ".npy"

    # old used during single channel testing
    # _, y_test = make_windows(np.load("data/test/M-6.npy")) 
    # y_hat = np.load("data/hundman_ref/y_hat/M-6.npy")

    _, y_test = make_windows(np.load(data_src_str)) 
    y_hat = np.load(hund_ref_str)

    # 2017 = 2017 = 2277 - 260 (lookback + pred) so we're good
    # the predictions and the windows align
    # print(len(y_hat), len(y_test))

    return y_hat, y_test

def build_errors_inputs(y_hat, y_test, chan_id):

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
        id = chan_id,
        y_test = y_test,
        y_hat = y_hat
    )

    return config, chan


def run_channel(config, chan, run_id="hundman_check"):
    # minimal threshold logic for reproducing Hundman's ranges
    # of true positive anomalies on one single data channel (M-1, or M-6)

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
    # print("Error Range:", errors.E_seq)
    return errors.E_seq



def score(detected, labels):

    found = set() # use a set for true positives in case 2 ranges overlap same label
    fp = 0       

    for s, e in detected:
        hit = False
        for i, (a, b) in enumerate(labels):
            if s <= b and a <= e:
                found.add(i)
                hit = True
        if not hit:
            fp += 1

    tp = len(found)
    fn = len(labels) - tp # only ever 0 or 1

    return tp, fp, fn


def main():

    # get the channel IDs all into one list
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    channels = msl["chan_id"].tolist()
    # print(len(channels)) # correctly 27 for all MSL channel id's

    # keep a running total of true positives, false negatives & false positives
    tot_tp = 0
    tot_fn = 0
    tot_fp = 0

    for chan_id in channels:

        y_hat, y_test = verify_true_preds(chan_id)
        config, chan = build_errors_inputs(y_hat, y_test, chan_id)
        detected = run_channel(config, chan)

        row = msl[msl["chan_id"] == chan_id].iloc[0]       
        labels = ast.literal_eval(row["anomaly_sequences"]) # what NASA labeled real

        #print(detected, labels)

        tp, fp, fn = score(detected, labels) # score predicted against actual

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

    print("\nTrue Positives:", tot_tp)
    print("False Positives:", tot_fp)
    print("False Negatives:", tot_fn)

    P_score = tot_tp / (tot_tp + tot_fp)
    R_score = tot_tp / (tot_tp + tot_fn)
    F1_score = 2 * P_score * R_score / (P_score + R_score)

    print("\nP:", P_score)
    print("R:", R_score)
    print("F1:", F1_score)

if __name__ == "__main__":
    main()