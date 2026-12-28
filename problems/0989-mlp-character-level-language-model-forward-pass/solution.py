import numpy as np

def mlp_forward_loss(X, Y, C, W1, b1, W2, b2):
    """
    Forward pass of an MLP character-level language model.
    Returns mean cross-entropy loss as a float.
    """
    emb = np.array([])
    emb = []
    for ch in X:
        emb.append(C[ch].tolist())
    emb = np.array(emb)
    flat = emb.reshape(X.shape[0], -1)
    h = np.tanh(flat @ W1 + b1)
    logits = h @ W2 + b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    softmax = np.exp(logits) / (np.exp(logits)).sum(axis=1, keepdims=True)
    cross_entropy_loss = -np.log(softmax[np.arange(Y.shape[0]), Y]).mean()
    return cross_entropy_loss
    pass
