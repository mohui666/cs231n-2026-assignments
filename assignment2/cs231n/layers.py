from builtins import range
import numpy as np
from .array_backend import array_module


def affine_forward(x, w, b):
    """Computes the forward pass for an affine (fully connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    out = x.reshape(x.shape[0], -1) @ w + b
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """Computes the backward pass for an affine (fully connected) layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    flat_x = x.reshape(x.shape[0], -1)
    dx = (dout @ w.T).reshape(x.shape)
    dw = flat_x.T @ dout
    db = dout.sum(axis=0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = np.maximum(x, 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    x = cache
    dx = dout * (x > 0)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def softmax_loss(x, y):
    """Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    num_train = x.shape[0]
    rows = np.arange(num_train)
    shifted = x - x.max(axis=1, keepdims=True)
    dx = np.exp(shifted)
    normalizer = dx.sum(axis=1, keepdims=True)
    loss = (np.log(normalizer[:, 0]) - shifted[rows, y]).mean()
    dx /= normalizer
    dx[rows, y] -= 1
    dx /= num_train
    return loss, dx



def _normalize(x, axis, eps):
    centered = x - x.mean(axis=axis, keepdims=True)
    inv_std = 1 / np.sqrt(np.square(centered).mean(axis=axis, keepdims=True) + eps)
    return centered * inv_std, inv_std


def _normalization_backward(dout, normalized, inv_std, axis):
    mean = dout.mean(axis=axis, keepdims=True)
    projection = (dout * normalized).mean(axis=axis, keepdims=True)
    return inv_std * (dout - mean - normalized * projection)


def batchnorm_forward(x, gamma, beta, bn_param):
    """Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param['mode']
    eps = bn_param.get('eps', 1e-5)
    momentum = bn_param.get('momentum', 0.9)
    xp = array_module(x)
    if 'running_mean' not in bn_param:
        bn_param['running_mean'] = xp.zeros(x.shape[1], dtype=x.dtype)
    if 'running_var' not in bn_param:
        bn_param['running_var'] = xp.zeros(x.shape[1], dtype=x.dtype)
    mean, var = bn_param['running_mean'], bn_param['running_var']
    if mode == 'train':
        batch_mean = x.mean(axis=0)
        centered = x - batch_mean
        batch_var = np.square(centered).mean(axis=0)
        inv_std = 1 / np.sqrt(batch_var + eps)
        normalized = centered * inv_std
        bn_param['running_mean'] = momentum * mean + (1 - momentum) * batch_mean
        bn_param['running_var'] = momentum * var + (1 - momentum) * batch_var
        cache = (centered, normalized, inv_std, gamma)
    elif mode == 'test':
        normalized = (x - mean) / np.sqrt(var + eps)
        cache = None
    else:
        raise ValueError(f'Invalid batch norm mode: {mode}')
    return normalized * gamma + beta, cache


def batchnorm_backward(dout, cache):
    """Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    centered, normalized, inv_std, gamma = cache
    dnormalized = dout * gamma
    dvar = -0.5 * (dnormalized * centered).sum(axis=0) * inv_std ** 3
    dcentered = dnormalized * inv_std + 2 * centered * dvar / dout.shape[0]
    dx = dcentered - dcentered.mean(axis=0)
    dgamma = (dout * normalized).sum(axis=0)
    dbeta = dout.sum(axis=0)
    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    _, normalized, inv_std, gamma = cache
    dx = _normalization_backward(dout * gamma, normalized, inv_std, axis=0)
    return dx, (dout * normalized).sum(axis=0), dout.sum(axis=0)


def layernorm_forward(x, gamma, beta, ln_param):
    """Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    normalized, inv_std = _normalize(x, axis=1, eps=ln_param.get('eps', 1e-5))
    return normalized * gamma + beta, (normalized, inv_std, gamma)


def layernorm_backward(dout, cache):
    """Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    normalized, inv_std, gamma = cache
    dx = _normalization_backward(dout * gamma, normalized, inv_std, axis=1)
    return dx, (dout * normalized).sum(axis=0), dout.sum(axis=0)


def dropout_forward(x, dropout_param):
    """Forward pass for inverted dropout.

    Note that this is different from the vanilla version of dropout.
    Here, p is the probability of keeping a neuron output, as opposed to
    the probability of dropping a neuron output.
    See http://cs231n.github.io/neural-networks-2/#reg for more details.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.
    """
    p, mode = dropout_param['p'], dropout_param['mode']
    if not 0 < p <= 1:
        raise ValueError('Dropout keep probability must be in (0, 1]')
    mask = None
    if mode == 'train':
        xp = array_module(x)
        seed = dropout_param.get('seed')
        rng = xp.random if seed is None else xp.random.RandomState(seed)
        mask = (rng.random_sample(x.shape) < p).astype(x.dtype) / p
        out = x * mask
    elif mode == 'test':
        out = x
    else:
        raise ValueError(f'Invalid dropout mode: {mode}')
    return out, (mode, mask)


def dropout_backward(dout, cache):
    """Backward pass for inverted dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    mode, mask = cache
    return dout * mask if mode == 'train' else dout


def conv_forward_naive(x, w, b, conv_param):
    """A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    stride, pad = conv_param['stride'], conv_param['pad']
    n, _, height, width = x.shape
    filters, _, kh, kw = w.shape
    out_h = 1 + (height + 2 * pad - kh) // stride
    out_w = 1 + (width + 2 * pad - kw) // stride
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.empty((n, filters, out_h, out_w), dtype=np.result_type(x, w, b))
    weights = w.reshape(filters, -1)
    for i in range(out_h):
        for j in range(out_w):
            h, k = i * stride, j * stride
            patch = padded[:, :, h:h + kh, k:k + kw].reshape(n, -1)
            out[:, :, i, j] = patch @ weights.T + b
    return out, (x, w, padded, stride, pad)


def conv_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    x, w, padded, stride, pad = cache
    n, c, height, width = x.shape
    filters, _, kh, kw = w.shape
    dq = np.zeros_like(padded)
    dw = np.zeros_like(w)
    flat_w = w.reshape(filters, -1)
    for i in range(dout.shape[2]):
        for j in range(dout.shape[3]):
            h, k = i * stride, j * stride
            patch = padded[:, :, h:h + kh, k:k + kw].reshape(n, -1)
            upstream = dout[:, :, i, j]
            dw += (upstream.T @ patch).reshape(w.shape)
            dq[:, :, h:h + kh, k:k + kw] += (upstream @ flat_w).reshape(n, c, kh, kw)
    dx = dq[:, :, pad:pad + height, pad:pad + width]
    db = dout.sum(axis=(0, 2, 3))
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    n, c, height, width = x.shape
    kh, kw = pool_param['pool_height'], pool_param['pool_width']
    stride = pool_param['stride']
    oh, ow = 1 + (height - kh) // stride, 1 + (width - kw) // stride
    out = np.empty((n, c, oh, ow), dtype=x.dtype)
    indices = np.empty(out.shape, dtype=np.intp)
    for i in range(oh):
        for j in range(ow):
            h, k = i * stride, j * stride
            patch = x[:, :, h:h + kh, k:k + kw].reshape(n, c, -1)
            out[:, :, i, j] = patch.max(axis=2)
            indices[:, :, i, j] = patch.argmax(axis=2)
    return out, (x, indices, kh, kw, stride)


def max_pool_backward_naive(dout, cache):
    """A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    x, indices, kh, kw, stride = cache
    dx = np.zeros_like(x)
    images = np.arange(x.shape[0])[:, None]
    channels = np.arange(x.shape[1])[None, :]
    for i in range(dout.shape[2]):
        for j in range(dout.shape[3]):
            chosen = indices[:, :, i, j]
            rows = i * stride + chosen // kw
            cols = j * stride + chosen % kw
            dx[images, channels, rows, cols] += dout[:, :, i, j]
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    n, c, h, w = x.shape
    features = x.transpose(0, 2, 3, 1).reshape(-1, c)
    out, cache = batchnorm_forward(features, gamma, beta, bn_param)
    return out.reshape(n, h, w, c).transpose(0, 3, 1, 2), cache


def spatial_batchnorm_backward(dout, cache):
    """Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    n, c, h, w = dout.shape
    flat = dout.transpose(0, 2, 3, 1).reshape(-1, c)
    dx, dgamma, dbeta = batchnorm_backward_alt(flat, cache)
    return dx.reshape(n, h, w, c).transpose(0, 3, 1, 2), dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """Computes the forward pass for spatial group normalization.
    
    In contrast to layer normalization, group normalization splits each entry in the data into G
    contiguous pieces, which it then normalizes independently. Per-feature shifting and scaling
    are then applied to the data, in a manner identical to that of batch normalization and layer
    normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    n, c, h, w = x.shape
    if c % G != 0:
        raise ValueError('Group count must divide the number of channels')
    grouped, inv_std = _normalize(x.reshape(n, G, -1), axis=2, eps=gn_param.get('eps', 1e-5))
    normalized = grouped.reshape(n, c, h, w)
    out = normalized * gamma.reshape(1, c, 1, 1) + beta.reshape(1, c, 1, 1)
    return out, (grouped, inv_std, gamma, beta.shape)


def spatial_groupnorm_backward(dout, cache):
    """Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    grouped, inv_std, gamma, beta_shape = cache
    n, c, h, w = dout.shape
    dnormalized = dout * gamma.reshape(1, c, 1, 1)
    dx = _normalization_backward(dnormalized.reshape(grouped.shape), grouped, inv_std, axis=2)
    dgamma = (dout * grouped.reshape(dout.shape)).sum(axis=(0, 2, 3)).reshape(gamma.shape)
    dbeta = dout.sum(axis=(0, 2, 3)).reshape(beta_shape)
    return dx.reshape(n, c, h, w), dgamma, dbeta
