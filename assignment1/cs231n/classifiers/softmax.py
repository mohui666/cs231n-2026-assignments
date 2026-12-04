from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    loss = 0.0
    dW = np.zeros_like(W)
    num_train = X.shape[0]
    for i in range(num_train):
        shifted = X[i] @ W
        shifted -= shifted.max()
        probabilities = np.exp(shifted)
        normalizer = probabilities.sum()
        loss += np.log(normalizer) - shifted[y[i]]

        probabilities /= normalizer
        probabilities[y[i]] -= 1
        dW += X[i, :, None] * probabilities

    loss = loss / num_train + reg * np.square(W).sum()
    dW = dW / num_train + 2 * reg * W
    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    num_train = X.shape[0]
    rows = np.arange(num_train)
    shifted = X @ W
    shifted -= shifted.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    normalizer = probabilities.sum(axis=1, keepdims=True)
    loss = (np.log(normalizer[:, 0]) - shifted[rows, y]).mean()
    loss += reg * np.square(W).sum()

    probabilities /= normalizer
    probabilities[rows, y] -= 1
    dW = (X.T @ probabilities) / num_train + 2 * reg * W
    return loss, dW
