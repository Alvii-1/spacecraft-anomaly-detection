# Zohaib Alvi
# This file was used to help me understand the data and view a sample of anomalies
# Always activate the venv with source .venv/bin/activate

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast

def data_verif():
    # Get train data, print shape, min, max, and unique values
    m1_train_data = np.load("data/train/M-1.npy")
    print("Shape of M-1 Training Data:",m1_train_data.shape) 
    print("MIN of M-1 Train Data",np.min(m1_train_data[:, 0]))
    print("MAX of M-1 Train Data",np.max(m1_train_data[:, 0]))
    print("Unique values in M-1 Train Data:" ,np.unique(m1_train_data[:, 1:])) # 1-54

    # Print the period between the sharp rising edges
    x = m1_train_data[:, 0]
    high = x > 0.95
    rises = np.flatnonzero(high[1:] & ~high[:-1]) + 1
    periods = np.diff(rises)
    print("Pulse Period Size of Train Data:",periods, np.median(periods))
    # This shows that there is irregularity between the pulse periods in the training data, so orig proposal 
    # of 30 steps will cause over-reporting errors. I will run at 50 as a second size to test on later
    # Also important to note is the median which was 43 and some outliers like 16 and 86 far beyond trend
    # Other channels besides M-1 will have other periods


    # Same for the testing data
    m1_test_data = np.load("data/test/M-1.npy")
    print("\nShape of M-1 Test Data:",m1_test_data.shape) 
    print("MIN of M-1 Test Data",np.min(m1_test_data[:, 0]))
    print("MAX of M-1 Test Data",np.max(m1_test_data[:, 0]))
    print("Unique values in M-1 Test Data:" ,np.unique(m1_test_data[:, 1:]))
    print()

    # Load labeled anomalies CSV, isolate spacecraft == MSL, counting 
    # al the sequences across MSL rows
    anoms_csv = pd.read_csv("data/labeled_anomalies.csv")
    msl = anoms_csv[anoms_csv["spacecraft"] == "MSL"]
    total = sum(len(ast.literal_eval(s)) for s in msl["anomaly_sequences"])
    
    # Get M-1's entire row and isolate anomaly sequences to a new list
    m1_row = msl[msl["chan_id"] == "M-1"].iloc[0]
    m1_anom_seqs = ast.literal_eval(m1_row["anomaly_sequences"])

    # data integrity check should be 36 and 2277 (passed)
    print(total)
    print(m1_row)
    print(m1_row["num_values"])

    # Plot the data
    fig, (ax_tr, ax_te) = plt.subplots(2, 1, figsize=(12, 6))
    ax_tr.plot(m1_train_data[:, 0])
    ax_te.plot(m1_test_data[:, 0])

    # shade each anomly in the ax_te plot with axvspan
    for a, b in m1_anom_seqs:
        ax_te.axvspan(a, b, alpha=0.3, color="red")

    ax_tr.set_title("M-1 train (nominal)")
    ax_te.set_title("M-1 test (red = labeled anomalies)")
    ax_te.set_xlabel("time step")

    for ax in (ax_tr, ax_te):
        ax.set_ylabel("scaled value")
    fig.tight_layout()

    fig.savefig("results/M-1_explore.png")


def main():
    data_verif() # doing data verification to understand how the data looks on one sample and what anomalies look like 

    

if __name__ == "__main__":
    print("\nML Project for Spacecraft Anomaly Detection\n----------\n")
    main()