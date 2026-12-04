import numpy as np
import torch
from ..rnn_layers_pytorch import *


class CaptioningRNN:
    """
    A CaptioningRNN produces captions from image features using a recurrent
    neural network.

    The RNN receives input vectors of size D, has a vocab size of V, works on
    sequences of length T, has an RNN hidden dimension of H, uses word vectors
    of dimension W, and operates on minibatches of size N.

    Note that we don't use any regularization for the CaptioningRNN.
    """

    def __init__(
        self,
        word_to_idx,
        input_dim=512,
        wordvec_dim=128,
        hidden_dim=128,
        cell_type="rnn",
        dtype=torch.float32,
        device=None,
    ):
        """
        Construct a new CaptioningRNN instance.

        Inputs:
        - word_to_idx: A dictionary giving the vocabulary. It contains V entries,
          and maps each string to a unique integer in the range [0, V).
        - input_dim: Dimension D of input image feature vectors.
        - wordvec_dim: Dimension W of word vectors.
        - hidden_dim: Dimension H for the hidden state of the RNN.
        - cell_type: What type of RNN to use; either 'rnn' or 'lstm'.
        - dtype: numpy datatype to use; use float32 for training and float64 for
          numeric gradient checking.
        - device: Optional torch device for the parameters.
        """
        if cell_type not in {"rnn", "lstm"}:
            raise ValueError('Invalid cell_type "%s"' % cell_type)

        self.cell_type = cell_type
        self.dtype = dtype
        self.word_to_idx = word_to_idx
        self.idx_to_word = {i: w for w, i in word_to_idx.items()}
        self.params = {}

        vocab_size = len(word_to_idx)

        self._null = word_to_idx["<NULL>"]
        self._start = word_to_idx.get("<START>", None)
        self._end = word_to_idx.get("<END>", None)

        # Initialize word vectors
        self.params["W_embed"] = torch.randn(vocab_size, wordvec_dim)
        self.params["W_embed"] /= 100

        # Initialize CNN -> hidden state projection parameters
        self.params["W_proj"] = torch.randn(input_dim, hidden_dim)
        self.params["W_proj"] /= np.sqrt(input_dim)
        self.params["b_proj"] = torch.zeros(hidden_dim)

        # Initialize parameters for the RNN
        dim_mul = {"lstm": 4, "rnn": 1}[cell_type]
        self.params["Wx"] = torch.randn(wordvec_dim, dim_mul * hidden_dim)
        self.params["Wx"] /= np.sqrt(wordvec_dim)
        self.params["Wh"] = torch.randn(hidden_dim, dim_mul * hidden_dim)
        self.params["Wh"] /= np.sqrt(hidden_dim)
        self.params["b"] = torch.zeros(dim_mul * hidden_dim)

        # Initialize output to vocab weights
        self.params["W_vocab"] = torch.randn(hidden_dim, vocab_size)
        self.params["W_vocab"] /= np.sqrt(hidden_dim)
        self.params["b_vocab"] = torch.zeros(vocab_size)

        # Cast parameters to correct dtype
        for k, v in self.params.items():
            self.params[k] = v.to(dtype=self.dtype, device=device)

    def loss(self, features, captions):
        """
        Compute training-time loss for the RNN. We input image features and
        ground-truth captions for those images, and use an RNN (or LSTM) to compute
        loss and gradients on all parameters.

        Inputs:
        - features: Input image features, of shape (N, D)
        - captions: Ground-truth captions; an integer array of shape (N, T + 1) where
          each element is in the range 0 <= y[i, t] < V

        Returns a tuple of:
        - loss: Scalar loss
        """
        p = self.params
        features = torch.as_tensor(features, device=p['W_proj'].device, dtype=p['W_proj'].dtype)
        captions = torch.as_tensor(captions, device=features.device, dtype=torch.long)
        captions_in, captions_out = captions[:, :-1], captions[:, 1:]
        h0 = affine_forward(features, p['W_proj'], p['b_proj'])
        words = word_embedding_forward(captions_in, p['W_embed'])
        recurrent = rnn_forward if self.cell_type == 'rnn' else lstm_forward
        hidden = recurrent(words, h0, p['Wx'], p['Wh'], p['b'])
        scores = temporal_affine_forward(hidden, p['W_vocab'], p['b_vocab'])
        return temporal_softmax_loss(scores, captions_out, captions_out != self._null)

    @torch.no_grad()
    def sample(self, features, max_length=30):
        """
        Run a test-time forward pass for the model, sampling captions for input
        feature vectors.

        At each timestep, we embed the current word, pass it and the previous hidden
        state to the RNN to get the next hidden state, use the hidden state to get
        scores for all vocab words, and choose the word with the highest score as
        the next word. The initial hidden state is computed by applying an affine
        transform to the input image features, and the initial word is the <START>
        token.

        For LSTMs you will also have to keep track of the cell state; in that case
        the initial cell state should be zero.

        Inputs:
        - features: Array of input image features of shape (N, D).
        - max_length: Maximum length T of generated captions.

        Returns:
        - captions: Array of shape (N, max_length) giving sampled captions,
          where each element is an integer in the range [0, V). The first element
          of captions should be the first sampled word, not the <START> token.
        """
        p = self.params
        features = torch.as_tensor(features, device=p['W_proj'].device, dtype=p['W_proj'].dtype)
        n = features.shape[0]
        captions = torch.full((n, max_length), self._null, dtype=torch.long, device=features.device)
        current = torch.full((n,), self._start, dtype=torch.long, device=features.device)
        hidden = affine_forward(features, p['W_proj'], p['b_proj'])
        cell = torch.zeros_like(hidden)
        finished = torch.zeros(n, dtype=torch.bool, device=features.device)
        for t in range(max_length):
            word = word_embedding_forward(current, p['W_embed'])
            if self.cell_type == 'rnn':
                hidden = rnn_step_forward(word, hidden, p['Wx'], p['Wh'], p['b'])
            else:
                hidden, cell = lstm_step_forward(word, hidden, cell, p['Wx'], p['Wh'], p['b'])
            current = (hidden @ p['W_vocab'] + p['b_vocab']).argmax(dim=1)
            captions[:, t] = torch.where(finished, self._null, current)
            if self._end is not None:
                finished |= current == self._end
                if finished.all():
                    break
        return captions
