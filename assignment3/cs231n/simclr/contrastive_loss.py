import torch
import numpy as np


def sim(z_i, z_j):
    """Normalized dot product between two vectors.

    Inputs:
    - z_i: 1xD tensor.
    - z_j: 1xD tensor.
    
    Returns:
    - A scalar value that is the normalized dot product between z_i and z_j.
    """
    return torch.nn.functional.cosine_similarity(z_i.reshape(-1), z_j.reshape(-1), dim=0)


def simclr_loss_naive(out_left, out_right, tau):
    """Compute the contrastive loss L over a batch (naive loop version).
    
    Input:
    - out_left: NxD tensor; output of the projection head g(), left branch in SimCLR model.
    - out_right: NxD tensor; output of the projection head g(), right branch in SimCLR model.
    Each row is a z-vector for an augmented sample in the batch. The same row in out_left and out_right form a positive pair. 
    In other words, (out_left[k], out_right[k]) form a positive pair for all k=0...N-1.
    - tau: scalar value, temperature parameter that determines how fast the exponential increases.
    
    Returns:
    - A scalar value; the total loss across all positive pairs in the batch. See notebook for definition.
    """
    embeddings = torch.cat((out_left, out_right), dim=0)
    n = len(out_left)
    total = embeddings.new_zeros(())
    for i, anchor in enumerate(embeddings):
        neighbors = torch.stack([sim(anchor, other) / tau for j, other in enumerate(embeddings) if i != j])
        positive = sim(anchor, embeddings[(i + n) % (2 * n)]) / tau
        total += torch.logsumexp(neighbors, dim=0) - positive
    return total / (2 * n)


def sim_positive_pairs(out_left, out_right):
    """Normalized dot product between positive pairs.

    Inputs:
    - out_left: NxD tensor; output of the projection head g(), left branch in SimCLR model.
    - out_right: NxD tensor; output of the projection head g(), right branch in SimCLR model.
    Each row is a z-vector for an augmented sample in the batch.
    The same row in out_left and out_right form a positive pair.
    
    Returns:
    - A Nx1 tensor; each row k is the normalized dot product between out_left[k] and out_right[k].
    """
    return torch.nn.functional.cosine_similarity(out_left, out_right, dim=1).unsqueeze(1)


def compute_sim_matrix(out):
    """Compute a 2N x 2N matrix of normalized dot products between all pairs of augmented examples in a batch.

    Inputs:
    - out: 2N x D tensor; each row is the z-vector (output of projection head) of a single augmented example.
    There are a total of 2N augmented examples in the batch.
    
    Returns:
    - sim_matrix: 2N x 2N tensor; each element i, j in the matrix is the normalized dot product between out[i] and out[j].
    """
    normalized = torch.nn.functional.normalize(out, dim=1)
    return normalized @ normalized.T


def simclr_loss_vectorized(out_left, out_right, tau, device='cuda'):
    """Compute the contrastive loss L over a batch (vectorized version). No loops are allowed.
    
    Inputs and output are the same as in simclr_loss_naive.
    """
    n = out_left.size(0)
    embeddings = torch.cat((out_left, out_right), dim=0)
    similarity = compute_sim_matrix(embeddings) / tau
    rows = torch.arange(2 * n, device=embeddings.device)
    positives = similarity[rows, (rows + n) % (2 * n)]
    diagonal = torch.eye(2 * n, device=embeddings.device, dtype=torch.bool)
    neighbors = similarity.masked_fill(diagonal, -torch.inf)
    return (torch.logsumexp(neighbors, dim=1) - positives).mean()


def rel_error(x,y):
    return np.max(np.abs(x - y) / (np.maximum(1e-8, np.abs(x) + np.abs(y))))