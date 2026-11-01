import numpy as np

def make_windows(arr, l_s = 250, n_pred = 10):

    # We are essentially reusing Hundman's version to keep the window at 250
    # for the look-back size and building off of that

    # TODO: build list of iwndows (same loop as shape_data)
    # TODO: X = pas part, all 55 features
    # TODO: y = future part, column 0 only

    data = []
    for i in range(len(arr) - l_s - n_pred):
        data.append(arr[i:i + l_s + n_pred])    
    data = np.array(data)

    X = data[:, :-n_pred, :]
    y = data[:, -n_pred:, 0] # telem val not at pos 0

    return X, y


def main():

    # constructing a prediction window for later thresholding 
    # over the entire series we want to look back at 250 past 
    # steps and then try to guess at the next 10
    # number of windows defined as 
    # N = T - l_s - n_pred
    # N = series_len - past_len - pred_len + 1
    # for M-1 train that becomes 2209 - 250 - 10 = 1949 because we ignore
    # the final + 1 as the paper did

    # we choose 250 steps, allowing the LSTM to use 250 and the linear to use 
    # the final 30/50 to keep weights small, and usually the most relevant 
    # data is most recent anyways ( i hope, if not thats reportable )

    m1_data = np.load("data/train/M-1.npy")
    X, y = make_windows(m1_data)
    print(X.shape, y.shape)                     # expect 1949, 250, 55 and 1949, 10
    print(y[0, 0] == m1_data[250,0])            # true
    print(X[0, -1, 0] == m1_data[249, 0])       # true
    

if __name__ == "__main__":
    print("\nML Project for Spacecraft Anomaly Detection\n----------\n")
    main()