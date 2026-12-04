from builtins import range
from builtins import object
import numpy as np

from ..layers import *
from ..layer_utils import *


class FullyConnectedNet(object):
    """Class for a multi-layer fully connected neural network.

    Network contains an arbitrary number of hidden layers, ReLU nonlinearities,
    and a softmax loss function. This will also implement dropout and batch/layer
    normalization as options. For a network with L layers, the architecture will be

    {affine - [batch/layer norm] - relu - [dropout]} x (L - 1) - affine - softmax

    where batch/layer normalization and dropout are optional and the {...} block is
    repeated L - 1 times.

    Learnable parameters are stored in the self.params dictionary and will be learned
    using the Solver class.
    """

    def __init__(
        self,
        hidden_dims,
        input_dim=3 * 32 * 32,
        num_classes=10,
        dropout_keep_ratio=1,
        normalization=None,
        reg=0.0,
        weight_scale=1e-2,
        dtype=np.float32,
        seed=None,
    ):
        """Initialize a new FullyConnectedNet.

        Inputs:
        - hidden_dims: A list of integers giving the size of each hidden layer.
        - input_dim: An integer giving the size of the input.
        - num_classes: An integer giving the number of classes to classify.
        - dropout_keep_ratio: Scalar between 0 and 1 giving dropout strength.
            If dropout_keep_ratio=1 then the network should not use dropout at all.
        - normalization: What type of normalization the network should use. Valid values
            are "batchnorm", "layernorm", or None for no normalization (the default).
        - reg: Scalar giving L2 regularization strength.
        - weight_scale: Scalar giving the standard deviation for random
            initialization of the weights.
        - dtype: A numpy datatype object; all computations will be performed using
            this datatype. float32 is faster but less accurate, so you should use
            float64 for numeric gradient checking.
        - seed: If not None, then pass this random seed to the dropout layers.
            This will make the dropout layers deteriminstic so we can gradient check the model.
        """
        self.normalization = normalization
        self.use_dropout = dropout_keep_ratio != 1
        self.reg = reg
        self.num_layers = len(hidden_dims) + 1
        self.dtype = dtype
        self.params = {}
        dims = [input_dim, *hidden_dims, num_classes]
        for layer, (fan_in, fan_out) in enumerate(zip(dims, dims[1:]), 1):
            self.params[f'W{layer}'] = (weight_scale * np.random.randn(fan_in, fan_out)).astype(dtype)
            self.params[f'b{layer}'] = np.zeros(fan_out, dtype=dtype)
            if normalization is not None and layer < self.num_layers:
                self.params[f'gamma{layer}'] = np.ones(fan_out, dtype=dtype)
                self.params[f'beta{layer}'] = np.zeros(fan_out, dtype=dtype)
        self.dropout_param = {'p': dropout_keep_ratio, 'mode': 'train'}
        if seed is not None:
            self.dropout_param['seed'] = seed
        self.bn_params = [{} for _ in hidden_dims] if normalization is not None else []

    def loss(self, X, y=None):
        """Compute loss and gradient for the fully connected net.
        
        Inputs:
        - X: Array of input data of shape (N, d_1, ..., d_k)
        - y: Array of labels, of shape (N,). y[i] gives the label for X[i].

        Returns:
        If y is None, then run a test-time forward pass of the model and return:
        - scores: Array of shape (N, C) giving classification scores, where
            scores[i, c] is the classification score for X[i] and class c.

        If y is not None, then run a training-time forward and backward pass and
        return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping parameter
            names to gradients of the loss with respect to those parameters.
        """
        hidden = X.astype(self.dtype, copy=False)
        mode = 'test' if y is None else 'train'
        self.dropout_param['mode'] = mode
        norm_forward = {'batchnorm': batchnorm_forward, 'layernorm': layernorm_forward}.get(self.normalization)
        norm_backward = {'batchnorm': batchnorm_backward_alt, 'layernorm': layernorm_backward}.get(self.normalization)
        caches = []
        for layer in range(1, self.num_layers):
            hidden, affine_cache = affine_forward(hidden, self.params[f'W{layer}'], self.params[f'b{layer}'])
            norm_cache = None
            if norm_forward is not None:
                norm_param = self.bn_params[layer - 1]
                norm_param['mode'] = mode
                hidden, norm_cache = norm_forward(hidden, self.params[f'gamma{layer}'], self.params[f'beta{layer}'], norm_param)
            hidden, relu_cache = relu_forward(hidden)
            dropout_cache = None
            if self.use_dropout:
                hidden, dropout_cache = dropout_forward(hidden, self.dropout_param)
            caches.append((affine_cache, norm_cache, relu_cache, dropout_cache))

        last = self.num_layers
        scores, score_cache = affine_forward(hidden, self.params[f'W{last}'], self.params[f'b{last}'])
        if y is None:
            return scores

        loss, dout = softmax_loss(scores, y)
        dout, dW, db = affine_backward(dout, score_cache)
        grads = {f'W{last}': dW, f'b{last}': db}
        for layer in range(last - 1, 0, -1):
            affine_cache, norm_cache, relu_cache, dropout_cache = caches[layer - 1]
            if self.use_dropout:
                dout = dropout_backward(dout, dropout_cache)
            dout = relu_backward(dout, relu_cache)
            if norm_backward is not None:
                dout, grads[f'gamma{layer}'], grads[f'beta{layer}'] = norm_backward(dout, norm_cache)
            dout, grads[f'W{layer}'], grads[f'b{layer}'] = affine_backward(dout, affine_cache)
        for layer in range(1, last + 1):
            key = f'W{layer}'
            weights = self.params[key]
            loss += 0.5 * self.reg * np.square(weights).sum()
            grads[key] += self.reg * weights
        return loss, grads
