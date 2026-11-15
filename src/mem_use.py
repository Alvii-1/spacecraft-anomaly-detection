import numpy as np
from quant import quantize_int8

def mem_check(weights, quant_weights):

    mem_fp32 = weights.astype(np.float32).nbytes
    mem_int8 = quant_weights.nbytes + 4 + 4        # int8 weights + float32 bias + float32 scale
    print("\nMEM FP32:", mem_fp32, "INT8:", mem_int8)


def mem_check_CNN(model):
    fp32_bytes, int8_bytes = 0, 0
    for name, p in model.named_parameters():
        w = p.detach().numpy()
        fp32_bytes += w.astype(np.float32).nbytes
        if name.endswith("weight"):
            q, s = quantize_int8(w)
            int8_bytes += q.nbytes + 4                    # int8 weights + one float32 scale
        else:
            int8_bytes += w.astype(np.float32).nbytes     # biases stay fp32
    return fp32_bytes, int8_bytes