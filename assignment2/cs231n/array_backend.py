"""Select the array implementation while keeping the handwritten layer math."""

import numpy as np


def array_module(array):
    if hasattr(array, '__cuda_array_interface__'):
        import cupy

        return cupy
    return np
