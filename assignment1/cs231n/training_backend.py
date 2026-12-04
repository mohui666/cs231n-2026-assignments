"""Choose NumPy or CuPy arrays for the same manual neural-network training code."""

import os
import numpy as np


def training_backend(data):
    """Transfer train and validation arrays to CUDA if requested."""
    xp = np
    if os.environ.get("CS231N_CUDA") == "1":
        import cupy as cp

        xp = cp
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        print("Training backend: CuPy / CUDA -", properties["name"].decode())
    else:
        print("Training backend: NumPy / CPU")

    arrays = {key: xp.asarray(value) for key, value in data.items() if not key.endswith("_test")}
    return arrays, xp


def transfer_parameters(model, xp):
    """Keep the same model and parameter names on the selected array backend."""
    if xp is np:
        model.params = {
            name: value if isinstance(value, np.ndarray) else value.get()
            for name, value in model.params.items()
        }
    else:
        model.params = {name: xp.asarray(value) for name, value in model.params.items()}
    return model
