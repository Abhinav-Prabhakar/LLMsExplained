// Tested Python snippets for Lesson 5 (verbatim from the blueprint).

export const LOSS_PY = `# loss.py — softmax and cross-entropy, the stable way
import numpy as np

logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])   # (6,) one row of scores
target = 0                                           # " mat"

z = logits - logits.max()                            # shift: max becomes 0, no overflow
probs = np.exp(z) / np.exp(z).sum()                  # (6,) each in (0, 1), sum 1
loss = -np.log(probs[target])                        # scalar: surprise at the right token
ppl = np.exp(loss)                                   # scalar: perplexity

np.set_printoptions(precision=3, suppress=True)
print(probs)                                         # [0.428 0.235 0.157 0.096 0.058 0.026]
print(f"loss={loss:.3f} ppl={ppl:.2f}")               # loss=0.848 ppl=2.34`;

export const LOSS_OUT = `[0.428 0.235 0.157 0.096 0.058 0.026]
loss=0.848 ppl=2.34`;

export const BACKPROP_PY = `# backprop.py — blame at the logits, then one step further back
import numpy as np

logits = np.array([3.0, 2.4, 2.0, 1.5, 1.0, 0.2])    # (6,)
probs = np.exp(logits - logits.max()); probs /= probs.sum()
target = 0                                            # " mat"
dlogits = probs.copy()
dlogits[target] -= 1.0                                # [-0.572, 0.235, 0.157, ...]

h = np.array([1.5, 1.0])                              # (2,) toy stand-in for a 64-row
W = np.array([[1.0, 1.5], [1.2, 0.6], [0.8, 0.8],     # (6, 2) rows stand in for wte rows
              [1.0, 0.0], [0.4, 0.4], [0.2, -0.1]])   # W @ h == the logits above
dh = dlogits @ W                                      # (2,) blame for the hidden row
dW = np.outer(dlogits, h)                             # (6, 2) blame for each weight

def loss_of(Wx, hx):
    z = Wx @ hx; z -= z.max(); p = np.exp(z) / np.exp(z).sum()
    return -np.log(p[target])

eps = 1e-6                                            # finite-difference check
num = np.zeros_like(W)
for i in range(6):
    for k in range(2):
        E = np.zeros_like(W); E[i, k] = eps
        num[i, k] = (loss_of(W + E, h) - loss_of(W - E, h)) / (2 * eps)
print("dlogits", np.round(dlogits, 3))                # [-0.572  0.235  0.157  0.096  0.058  0.026]
print("dh", np.round(dh, 3), "dW[0]", np.round(dW[0], 3))  # dh [-0.04 -0.57] dW[0] [-0.858 -0.572]
print("max |num - dW| =", f"{np.abs(num - dW).max():.1e}")  # max |num - dW| = 9.3e-11`;

export const BACKPROP_OUT = `dlogits [-0.572  0.235  0.157  0.096  0.058  0.026]
dh [-0.04 -0.57] dW[0] [-0.858 -0.572]
max |num - dW| = 9.3e-11`;

export const OPTIM_PY = `# optim.py — AdamW steps on L(w) = 0.1 * (w - 3)^2, plus the LR clock
import math
import numpy as np

def lr_at(step, peak, warmup=8, total=40):
    if step < warmup:
        return peak * (step + 1) / warmup                   # linear warmup: 1/8 ... 8/8
    x = (step - warmup) / (total - 1 - warmup)              # 0 .. 1 across the cosine phase
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

def adamw(w, m, v, g, t, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g                               # momentum notebook
    v = b2 * v + (1 - b2) * g * g                           # variance notebook
    m_hat, v_hat = m / (1 - b1 ** t), v / (1 - b2 ** t)     # bias correction
    w = w * (1 - lr * wd)                                   # decoupled weight decay
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v

w, m, v = 0.0, 0.0, 0.0
for t in range(1, 4):
    g = 0.2 * (w - 3.0)                                     # slope of L(w)
    w, m, v = adamw(w, m, v, g, t, lr=0.10, wd=0.01)
    print(f"step {t}: w={w:.4f}  loss={0.1 * (w - 3) ** 2:.4f}")
print("clock:", [round(lr_at(s, 0.10), 4) for s in (0, 7, 16, 24, 39)])`;

export const OPTIM_OUT = `step 1: w=0.1000  loss=0.8410
step 2: w=0.1998  loss=0.7841
step 3: w=0.2993  loss=0.7294
clock: [0.0125, 0.1, 0.086, 0.0527, 0.01]`;

export const TRAIN_PY = `# train.py — get batches, forward, loss, blame backward, AdamW step
import math
import numpy as np

text = b"the cat sat on the mat. " * 12           # 288 bytes; a 24-byte phrase repeated
data = np.frombuffer(text, dtype=np.uint8)          # raw bytes, vocab 256
V, C, T, B = 256, 16, 24, 8
rng = np.random.default_rng(0)
params = {"wte": rng.normal(0, 0.08, (V, C)), "wpe": rng.normal(0, 0.08, (T, C))}
m = {k: np.zeros_like(p) for k, p in params.items()}    # AdamW momentum
v = {k: np.zeros_like(p) for k, p in params.items()}    # AdamW variance

def get_batch(rng):                                  # aligned 24-byte windows
    starts = rng.integers(0, len(data) // T - 1, B) * T
    x = np.stack([data[s:s + T] for s in starts])          # (B, T) inputs
    y = np.stack([data[s + 1:s + T + 1] for s in starts])  # (B, T) next bytes
    return x, y

def forward(x):                                      # (B, T) -> (B, T, V)
    h = params["wte"][x] + params["wpe"][:x.shape[1]]  # (B, T, C)
    return h @ params["wte"].T                         # tied head

def backward(x, y, logits):
    z = logits - logits.max(-1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(-1, keepdims=True)   # (B, T, V)
    loss = -np.log(probs[np.arange(B)[:, None], np.arange(T), y]).mean()
    dlogits = probs
    dlogits[np.arange(B)[:, None], np.arange(T), y] -= 1.0
    d = dlogits / (B * T)                            # (B, T, V)
    h = params["wte"][x] + params["wpe"][:T]
    dh = d @ params["wte"]                           # (B, T, C)
    dwte = d.reshape(-1, V).T @ h.reshape(-1, C)     # (V, C) through the head
    np.add.at(dwte, x.ravel(), dh.reshape(-1, C))    # (V, C) through the lookups
    dwpe = dh.sum(axis=0)                            # (T, C)
    return loss, {"wte": dwte, "wpe": dwpe}

def lr_at(step, peak=0.1, warmup=8, total=200):
    if step < warmup:
        return peak * (step + 1) / warmup
    x = (step - warmup) / (total - 1 - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * x)))

for step in range(200):                              # ---- the training loop ----
    x, y = get_batch(rng)                            # 1. batch of (x, y) pairs
    logits = forward(x)                              # 2. forward pass
    loss, grads = backward(x, y, logits)             # 3. surprise + blame backward
    lr = lr_at(step)                                 # 4. read the LR clock
    for k, p in params.items():                      # 5. AdamW nudge every weight
        g = grads[k]
        m[k] = 0.9 * m[k] + 0.1 * g
        v[k] = 0.999 * v[k] + 0.001 * g * g
        mh = m[k] / (1 - 0.9 ** (step + 1)); vh = v[k] / (1 - 0.999 ** (step + 1))
        p -= lr * mh / (np.sqrt(vh) + 1e-8) + lr * 0.01 * p
    if step % 50 == 0 or step == 199:
        print(f"step {step:3d}  loss {loss:.4f}  lr {lr:.4f}")

out = list(b"the cat ")                              # sample: one byte at a time
for _ in range(T - len(out)):
    out.append(int(np.argmax(forward(np.array([out]))[0, -1])))
print(bytes(out).decode("ascii", "replace"))`;

export const TRAIN_OUT = `step   0  loss 5.5350  lr 0.0125
step  50  loss 0.0002  lr 0.0897
step 100  loss 0.0002  lr 0.0576
step 150  loss 0.0002  lr 0.0238
step 199  loss 0.0002  lr 0.0100
the cat sat on the mat. `;

export type TrainTabId = "batch" | "forward" | "blame" | "step" | "sample";

/** 1-based line ranges of each stage in TRAIN_PY (verified against the printed lines). */
export const TAB_LINES: Record<TrainTabId, number[]> = {
  batch: [13, 14, 15, 16, 17, 44],
  forward: [19, 20, 21, 45],
  blame: [23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 46],
  step: [37, 38, 39, 40, 41, 47, 48, 49, 50, 51, 52, 53],
  sample: [57, 58, 59, 60],
};

export const TRAIN_TABS: { id: TrainTabId; num: number; label: string }[] = [
  { id: "batch", num: 1, label: "batch" },
  { id: "forward", num: 2, label: "forward" },
  { id: "blame", num: 3, label: "blame" },
  { id: "step", num: 4, label: "step" },
  { id: "sample", num: 5, label: "sample" },
];
