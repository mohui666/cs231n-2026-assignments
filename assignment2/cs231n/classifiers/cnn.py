from builtins import object
import numpy as np

from ..layers import *
from ..fast_layers import *
from ..layer_utils import *


class ThreeLayerConvNet(object):
    """
    A three-layer convolutional network with the following architecture:

    conv - relu - 2x2 max pool - affine - relu - affine - softmax

    The network operates on minibatches of data that have shape (N, C, H, W)
    consisting of N images, each with height H and width W and with C input
    channels.
    """

    def __init__(
        self,
        input_dim=(3, 32, 32),
        num_filters=32,
        filter_size=7,
        hidden_dim=100,
        num_classes=10,
        weight_scale=1e-3,
        reg=0.0,
        dtype=np.float32,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: Tuple (C, H, W) giving size of input data
        - num_filters: Number of filters to use in the convolutional layer
        - filter_size: Width/height of filters to use in the convolutional layer
        - hidden_dim: Number of units to use in the fully-connected hidden layer
        - num_classes: Number of scores to produce from the final affine layer.
        - weight_scale: Scalar giving standard deviation for random initialization
          of weights.
        - reg: Scalar giving L2 regularization strength
        - dtype: numpy datatype to use for computation.
        """
        self.reg = reg
        self.dtype = dtype
        channels, height, width = input_dim
        self.conv_param = {'stride': 1, 'pad': (filter_size - 1) // 2}
        self.pool_param = {'pool_height': 2, 'pool_width': 2, 'stride': 2}
        height = 1 + height + 2 * self.conv_param['pad'] - filter_size
        width = 1 + width + 2 * self.conv_param['pad'] - filter_size
        weight_shapes = [(num_filters, channels, filter_size, filter_size),
                         (num_filters * (height // 2) * (width // 2), hidden_dim),
                         (hidden_dim, num_classes)]
        self.params = {}
        for i, (shape, out_dim) in enumerate(zip(weight_shapes, (num_filters, hidden_dim, num_classes)), 1):
            self.params[f'W{i}'] = (weight_scale * np.random.randn(*shape)).astype(dtype)
            self.params[f'b{i}'] = np.zeros(out_dim, dtype=dtype)

    def loss(self, X, y=None):
        """
        Evaluate loss and gradient for the three-layer convolutional network.

        Input / output: Same API as TwoLayerNet in fc_net.py.
        """
        X = X.astype(self.dtype, copy=False)
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        W3, b3 = self.params['W3'], self.params['b3']
        pooled, pool_cache = conv_relu_pool_forward(X, W1, b1, self.conv_param, self.pool_param)
        hidden, hidden_cache = affine_relu_forward(pooled, W2, b2)
        scores, score_cache = affine_forward(hidden, W3, b3)
        if y is None:
            return scores

        loss, dscores = softmax_loss(scores, y)
        dhidden, dW3, db3 = affine_backward(dscores, score_cache)
        dpooled, dW2, db2 = affine_relu_backward(dhidden, hidden_cache)
        _, dW1, db1 = conv_relu_pool_backward(dpooled, pool_cache)
        loss += 0.5 * self.reg * sum(np.square(w).sum() for w in (W1, W2, W3))
        grads = {'W1': dW1 + self.reg * W1, 'b1': db1,
                 'W2': dW2 + self.reg * W2, 'b2': db2,
                 'W3': dW3 + self.reg * W3, 'b3': db3}
        return loss, grads
