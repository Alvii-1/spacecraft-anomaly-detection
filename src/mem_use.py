import numpy as np

def mem_check(weights, quant_weights):

    mem_fp32 = weights.astype(np.float32).nbytes
    mem_int8 = quant_weights.nbytes + 4 + 4        # int8 weights + float32 bias + float32 scale
    print("\nMEM FP32:", mem_fp32, "INT8:", mem_int8)