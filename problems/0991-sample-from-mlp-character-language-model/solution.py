import numpy as np

def sample_mlp_lm(C, W1, b1, W2, b2, block_size, itos, seed, max_tokens):
    # Your code here
    rng = np.random.default_rng(seed)
    C = np.asarray(C, dtype=float)
    W1 = np.asarray(W1, dtype=float)
    b1 = np.asarray(b1, dtype=float)
    W2 = np.asarray(W2, dtype=float)
    b2 = np.asarray(b2, dtype=float)

    vocab_size = C.shape[0]
    context = [0]*block_size
    output = ""

    for token in  range(max_tokens):
        e = C[context].reshape(-1)
        h = np.tanh(e @ W1 + b1)
        logits = h @ W2 + b2
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum(axis=0, keepdims=True)

        ix = rng.choice(vocab_size, p=probs)

        if ix==0:
            break
        output+=itos[ix]

        context = context[1:] + [ix]
    return output  
    pass