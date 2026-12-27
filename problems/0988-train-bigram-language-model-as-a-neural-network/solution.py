import numpy as np

def train_bigram_nn(xs, ys, vocab_size, lr=10.0, num_iters=100, alpha=0.0):
    """
    Train a one-layer neural-net bigram language model with full-batch gradient descent.

    Args:
        xs: list[int] of length N - input character indices in [0, vocab_size)
        ys: list[int] of length N - target next-character indices in [0, vocab_size)
        vocab_size: int V - number of distinct characters
        lr: float - learning rate
        num_iters: int - number of gradient descent steps
        alpha: float - L2 regularization strength on mean(W**2)

    Returns:
        list[list[float]] - trained weight matrix W of shape (V, V)
    """
    w = np.zeros((vocab_size, vocab_size))
    n = len(xs)
    xenc = np.zeros((n, vocab_size))
    xenc[np.arange(n), xs] = 1
    yenc = np.zeros((n, vocab_size))
    yenc[np.arange(n), ys] = 1
    for it in range(num_iters):
        logits = xenc @ w
        probs = (np.exp(logits))
        softmax_prob = probs / probs.sum(axis=1, keepdims=True)
        
        loss = -1/n * (np.log(softmax_prob)).sum() + alpha * (w*w).mean()
        
        grad = 1/n * xenc.T @ (softmax_prob-yenc) + w*(2*alpha/vocab_size**2)

        w -= lr*grad
    return w.tolist()
    pass