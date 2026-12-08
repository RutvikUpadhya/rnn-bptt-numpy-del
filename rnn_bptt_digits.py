"""
Vanilla RNN + Backpropagation Through Time in pure NumPy
---------------------------------------------------------
* Many-to-one RNN (tanh hidden units, softmax on the final valid timestep)
* Batched, with padding + masking for variable-length MFCC sequences
* Manual BPTT, global-norm gradient clipping, Adam optimiser
* Numerical gradient check (central differences)
* Hidden-state visualisation (heatmaps, PCA trajectories, gradient norm vs time)
* Spoken-digit classification from prepared MFCC sequences

Usage
-----
    # Demo on built-in synthetic data (no files needed):
    python rnn_bptt_digits.py

    # Real data:  X.npy -> (N, T, F) array, or object array of (T_i, F) arrays
    #             y.npy -> (N,) integer labels 0..9
    #             lengths.npy (optional) -> (N,) true sequence lengths
    python rnn_bptt_digits.py --x X.npy --y y.npy [--lengths lengths.npy]

If --lengths is omitted for a padded (N, T, F) array, lengths are inferred as
the index of the last non-zero frame + 1 (assumes zero padding).
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # save figures to disk; works without a display
import matplotlib.pyplot as plt


# =============================================================================
# 1. RNN model
# =============================================================================
class RNN:
    """
    h_t = tanh(x_t Wxh + h_{t-1} Whh + bh)           (frozen once t >= length)
    logits = h_last Why + by ;  p = softmax(logits)

    Padding is handled by *freezing* the hidden state after a sequence ends:
    h_{t+1} = h_t for padded steps, so the final state hs[:, T] is always the
    state at the last valid timestep.
    """

    def __init__(self, n_in, n_hidden, n_out, seed=0):
        rng = np.random.default_rng(seed)
        # Orthogonal recurrent init keeps early gradient norms well-behaved
        q, _ = np.linalg.qr(rng.normal(size=(n_hidden, n_hidden)))
        self.params = {
            "Wxh": rng.normal(0, 1.0 / np.sqrt(n_in), (n_in, n_hidden)),
            "Whh": q,
            "bh": np.zeros(n_hidden),
            "Why": rng.normal(0, 1.0 / np.sqrt(n_hidden), (n_hidden, n_out)),
            "by": np.zeros(n_out),
        }
        self.n_hidden = n_hidden

    # ---- forward ------------------------------------------------------------
    def forward(self, X, lengths):
        """X: (B, T, F), lengths: (B,). Returns logits (B, C) and cache."""
        p = self.params
        B, T, _ = X.shape
        H = self.n_hidden
        hs = np.zeros((B, T + 1, H), dtype=X.dtype)  # hs[:, 0] = h_0 = 0
        for t in range(T):
            a = X[:, t] @ p["Wxh"] + hs[:, t] @ p["Whh"] + p["bh"]
            h_new = np.tanh(a)
            active = (t < lengths)[:, None]
            hs[:, t + 1] = np.where(active, h_new, hs[:, t])
        logits = hs[:, T] @ p["Why"] + p["by"]
        return logits, (X, lengths, hs)

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    # ---- loss ---------------------------------------------------------------
    def loss(self, X, y, lengths):
        logits, _ = self.forward(X, lengths)
        return self._xent(logits, y)

    def _xent(self, logits, y):
        probs = self.softmax(logits)
        return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))

    def loss_and_cache(self, X, y, lengths):
        logits, cache = self.forward(X, lengths)
        probs = self.softmax(logits)
        loss = -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))
        return loss, (cache, probs, y)

    # ---- backward (BPTT) ----------------------------------------------------
    def backward(self, full_cache, track_norms=None):
        """
        Backpropagation through time.
        If track_norms is a list, appends per-timestep mean ||dL/da_t|| (t from
        T-1 down to 0) so we can plot how gradients decay going back in time.
        """
        (X, lengths, hs), probs, y = full_cache
        p = self.params
        B, T, _ = X.shape

        grads = {k: np.zeros_like(v) for k, v in p.items()}

        # Output layer
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B
        grads["Why"] = hs[:, T].T @ dlogits
        grads["by"] = dlogits.sum(axis=0)

        dh = dlogits @ p["Why"].T  # dL/dh_T, shape (B, H)

        for t in range(T - 1, -1, -1):
            active = (t < lengths)[:, None]
            h_t = hs[:, t + 1]
            # Only active samples pass through the tanh; padded samples simply
            # forward dh unchanged (since h_{t+1} = h_t there).
            da = dh * (1.0 - h_t ** 2) * active
            grads["Wxh"] += X[:, t].T @ da
            grads["Whh"] += hs[:, t].T @ da
            grads["bh"] += da.sum(axis=0)
            dh = da @ p["Whh"].T + dh * (~active)

            if track_norms is not None:
                n_active = active.sum()
                norm = np.linalg.norm(da, axis=1)[active[:, 0]].mean() if n_active else 0.0
                track_norms.append(norm)

        return grads


# =============================================================================
# 2. Optimiser + gradient clipping
# =============================================================================
class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_global_norm(grads, max_norm):
    total = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for k in grads:
            grads[k] *= scale
    return total


# =============================================================================
# 3. Numerical gradient check
# =============================================================================
def grad_check(eps=1e-5, tol=1e-6, seed=1, verbose=True):
    """Compare BPTT gradients to central differences on a tiny random problem."""
    rng = np.random.default_rng(seed)
    B, T, F, H, C = 4, 7, 5, 6, 3
    model = RNN(F, H, C, seed=seed)  # float64
    X = rng.normal(size=(B, T, F))
    lengths = np.array([7, 5, 3, 6])  # variable lengths exercise the masking
    y = rng.integers(0, C, B)

    _, cache = model.loss_and_cache(X, y, lengths)
    analytic = model.backward(cache)

    ok = True
    if verbose:
        print("\n=== Numerical gradient check (central differences) ===")
        print(f"{'param':<6}{'max rel. error':>16}   status")
    for name, p in model.params.items():
        numeric = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps
            lp = model.loss(X, y, lengths)
            p[idx] = old - eps
            lm = model.loss(X, y, lengths)
            p[idx] = old
            numeric[idx] = (lp - lm) / (2 * eps)
        a = analytic[name]
        rel = np.abs(a - numeric) / np.maximum(np.abs(a) + np.abs(numeric), 1e-8)
        worst = rel.max()
        passed = worst < tol
        ok &= passed
        if verbose:
            print(f"{name:<6}{worst:>16.3e}   {'PASS' if passed else 'FAIL'}")
    if verbose:
        print("Gradient check:", "ALL PASSED" if ok else "FAILED", "\n")
    return ok


# =============================================================================
# 4. Data utilities
# =============================================================================
def make_synthetic_digits(n_per_class=60, n_feat=13, seed=0):
    """
    Stand-in for real MFCCs so the script runs out of the box: each 'digit' has
    its own multi-frequency trajectory across feature dims, with random speed,
    length, phase jitter and noise.
    """
    rng = np.random.default_rng(seed)
    protos = rng.normal(size=(10, n_feat, 3))  # amplitude per (class, feat, harmonic)
    phases = rng.uniform(0, 2 * np.pi, size=(10, n_feat, 3))
    seqs, labels = [], []
    for c in range(10):
        for _ in range(n_per_class):
            T = rng.integers(25, 46)
            speed = rng.uniform(0.8, 1.2)
            t = np.linspace(0, 1, T) * speed
            x = np.zeros((T, n_feat))
            for k in range(3):
                x += protos[c, :, k] * np.sin(2 * np.pi * (k + 1) * t[:, None] + phases[c, :, k])
            x += rng.normal(scale=0.6, size=x.shape)
            seqs.append(x)
            labels.append(c)
    return seqs, np.array(labels)


def pad_sequences(seqs):
    lengths = np.array([len(s) for s in seqs])
    T, F = lengths.max(), seqs[0].shape[1]
    X = np.zeros((len(seqs), T, F))
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
    return X, lengths


def load_data(args):
    if args.x is None:
        print("No --x given: using synthetic MFCC-like data for the demo.")
        seqs, y = make_synthetic_digits()
        X, lengths = pad_sequences(seqs)
        return X, y, lengths

    raw = np.load(args.x, allow_pickle=True)
    y = np.load(args.y).astype(int)
    if raw.dtype == object:  # list of (T_i, F) arrays
        X, lengths = pad_sequences(list(raw))
    else:
        X = raw.astype(np.float64)
        if args.lengths:
            lengths = np.load(args.lengths).astype(int)
        else:
            nz = np.abs(X).sum(axis=2) > 0  # last non-zero frame + 1
            lengths = np.where(nz.any(1), X.shape[1] - np.argmax(nz[:, ::-1], axis=1), 1)
    return X, y, lengths


def stratified_split(y, fracs=(0.7, 0.15, 0.15), seed=0):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n_tr = int(fracs[0] * len(idx))
        n_va = int(fracs[1] * len(idx))
        tr += list(idx[:n_tr])
        va += list(idx[n_tr : n_tr + n_va])
        te += list(idx[n_tr + n_va :])
    return np.array(tr), np.array(va), np.array(te)


def normalise(X, lengths, train_idx):
    """Per-coefficient mean/std computed over valid training frames only."""
    frames = np.concatenate([X[i, : lengths[i]] for i in train_idx])
    mu, sd = frames.mean(0), frames.std(0) + 1e-8
    Xn = (X - mu) / sd
    for i in range(len(X)):  # keep padding at exactly zero
        Xn[i, lengths[i] :] = 0.0
    return Xn


# =============================================================================
# 5. Training / evaluation
# =============================================================================
def predict(model, X, lengths):
    logits, _ = model.forward(X, lengths)
    return logits.argmax(axis=1)


def evaluate(model, X, y, lengths):
    logits, _ = model.forward(X, lengths)
    return model._xent(logits, y), (logits.argmax(1) == y).mean()


def train(model, data, epochs=60, batch_size=32, lr=3e-3, clip=5.0, seed=0):
    (Xtr, ytr, ltr), (Xva, yva, lva) = data
    opt = Adam(model.params, lr=lr)
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "grad_norm": []}
    best_acc, best_params = -1, None

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(Xtr))
        losses, gnorms = [], []
        for s in range(0, len(order), batch_size):
            b = order[s : s + batch_size]
            # trim padding to the longest sequence in this batch (faster)
            Tb = ltr[b].max()
            loss, cache = model.loss_and_cache(Xtr[b, :Tb], ytr[b], ltr[b])
            grads = model.backward(cache)
            gnorms.append(clip_global_norm(grads, clip))
            opt.step(model.params, grads)
            losses.append(loss)

        vl, va = evaluate(model, Xva, yva, lva)
        hist["train_loss"].append(np.mean(losses))
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        hist["grad_norm"].append(np.mean(gnorms))
        if va > best_acc:
            best_acc = va
            best_params = {k: v.copy() for k, v in model.params.items()}
        if ep == 1 or ep % 5 == 0:
            print(f"epoch {ep:3d} | train loss {hist['train_loss'][-1]:.4f} | "
                  f"val loss {vl:.4f} | val acc {va:.3f} | |grad| {hist['grad_norm'][-1]:.2f}")

    model.params = best_params  # restore best-validation weights
    print(f"Restored best weights (val acc {best_acc:.3f})")
    return hist


def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


# =============================================================================
# 6. Visualisation
# =============================================================================
def plot_training(hist, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set(title="Cross-entropy loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(hist["val_acc"], color="tab:green")
    ax[1].set(title="Validation accuracy", xlabel="epoch", ylim=(0, 1.02))
    ax[2].plot(hist["grad_norm"], color="tab:red")
    ax[2].set(title="Mean gradient norm (pre-clip)", xlabel="epoch")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set(title="Confusion matrix (test)", xlabel="predicted", ylabel="true",
           xticks=range(cm.shape[0]), yticks=range(cm.shape[0]))
    plt.colorbar(im, fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_hidden_heatmaps(model, X, y, lengths, path, digits=(0, 1, 2, 3)):
    """Heatmap of h_t (units x time) for one example of each chosen digit."""
    fig, axes = plt.subplots(1, len(digits), figsize=(4 * len(digits), 3.6), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), digits):
        idx = np.where(y == d)[0]
        if len(idx) == 0:
            continue
        i = idx[0]
        _, (_, _, hs) = model.forward(X[i : i + 1], lengths[i : i + 1])
        h = hs[0, 1 : lengths[i] + 1].T  # (H, T_i)
        im = ax.imshow(h, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(title=f"digit {d}", xlabel="time step")
    np.atleast_1d(axes)[0].set_ylabel("hidden unit")
    plt.colorbar(im, ax=axes, fraction=0.02)
    plt.suptitle("Hidden-state evolution h_t (tanh, range [-1, 1])")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()


def plot_hidden_pca(model, X, y, lengths, path, per_class=3):
    """Project hidden trajectories onto the top-2 PCA directions."""
    trajs, labs = [], []
    for d in range(10):
        for i in np.where(y == d)[0][:per_class]:
            _, (_, _, hs) = model.forward(X[i : i + 1], lengths[i : i + 1])
            trajs.append(hs[0, 1 : lengths[i] + 1])
            labs.append(d)
    allh = np.concatenate(trajs)
    mu = allh.mean(0)
    _, _, Vt = np.linalg.svd(allh - mu, full_matrices=False)
    W = Vt[:2].T
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for tr, d in zip(trajs, labs):
        z = (tr - mu) @ W
        ax.plot(z[:, 0], z[:, 1], color=cmap(d), alpha=0.6, lw=1)
        ax.scatter(z[-1, 0], z[-1, 1], color=cmap(d), s=30, edgecolor="k", zorder=3)
    handles = [plt.Line2D([], [], color=cmap(d), label=str(d)) for d in range(10)]
    ax.legend(handles=handles, title="digit", ncol=2, fontsize=8)
    ax.set(title="Hidden-state trajectories in PCA space (dot = final state)",
           xlabel="PC1", ylabel="PC2")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_class_mean_final_state(model, X, y, lengths, path):
    """Average final hidden state per digit: how class-separable is h_T?"""
    _, (_, _, hs) = model.forward(X, lengths)
    hT = hs[:, -1]
    means = np.stack([hT[y == d].mean(0) for d in range(10)])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    im = ax.imshow(means, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(title="Mean final hidden state per digit", xlabel="hidden unit", ylabel="digit",
           yticks=range(10))
    plt.colorbar(im, fraction=0.025)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_gradient_flow(model, X, y, lengths, path):
    """||dL/da_t|| vs. distance from the end of the sequence (vanishing gradients)."""
    # Use only the longest sequences so 'steps back from the end' is well defined
    T = lengths.max()
    full = np.where(lengths == T)[0]
    if len(full) < 4:
        full = np.argsort(-lengths)[:16]
        T = lengths[full].min()
    Xs = X[full, :T]
    ls = np.minimum(lengths[full], T)
    loss, cache = model.loss_and_cache(Xs, y[full], ls)
    norms = []
    model.backward(cache, track_norms=norms)  # ordered from t=T-1 down to 0
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(len(norms)), np.array(norms) + 1e-30, marker="o", ms=3)
    ax.set(title="Gradient magnitude vs. steps back in time",
           xlabel="steps back from final timestep", ylabel="mean ||dL/da_t|| (log)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


# =============================================================================
# 7. Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", help="MFCC sequences .npy: (N,T,F) or object array of (T_i,F)")
    ap.add_argument("--y", help="labels .npy, shape (N,)")
    ap.add_argument("--lengths", help="optional true lengths .npy, shape (N,)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rnn_outputs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1) Verify BPTT against numerical gradients before trusting it
    if not grad_check():
        raise SystemExit("Gradient check failed - fix backward() before training.")

    # 2) Data
    X, y, lengths = load_data(args)
    n_classes = int(y.max()) + 1
    print(f"Data: X{X.shape}, {n_classes} classes, lengths {lengths.min()}-{lengths.max()}")
    tr, va, te = stratified_split(y, seed=args.seed)
    X = normalise(X, lengths, tr)
    data_tr = (X[tr], y[tr], lengths[tr])
    data_va = (X[va], y[va], lengths[va])
    data_te = (X[te], y[te], lengths[te])

    # 3) Train
    model = RNN(X.shape[2], args.hidden, n_classes, seed=args.seed)
    hist = train(model, (data_tr, data_va), epochs=args.epochs, batch_size=args.batch,
                 lr=args.lr, clip=args.clip, seed=args.seed)

    # 4) Test
    test_loss, test_acc = evaluate(model, *data_te)
    print(f"\nTEST  loss {test_loss:.4f} | accuracy {test_acc:.3f}")
    cm = confusion_matrix(data_te[1], predict(model, data_te[0], data_te[2]), n_classes)

    # 5) Figures
    plot_training(hist, f"{args.out}/training_curves.png")
    plot_confusion(cm, f"{args.out}/confusion_matrix.png")
    plot_hidden_heatmaps(model, *data_te, f"{args.out}/hidden_heatmaps.png")
    plot_hidden_pca(model, *data_te, f"{args.out}/hidden_pca.png")
    plot_class_mean_final_state(model, *data_te, f"{args.out}/mean_final_state.png")
    plot_gradient_flow(model, *data_te, f"{args.out}/gradient_flow.png")
    print(f"Figures saved to ./{args.out}/")


if __name__ == "__main__":
    main()
