"""Training loop: class-balanced BCE, Adam, early stopping on dev EER. Eval data never enters here."""
import copy
import time

import numpy as np
import torch

from hqcnn.metrics import eer


@torch.no_grad()
def scores(model, Z, chunk=4096):
    model.eval()
    return torch.cat([model(Z[i:i + chunk]) for i in range(0, len(Z), chunk)]).float().cpu().numpy()


def fit(model, Ztr, ytr, Zdev, ydev, *, seed, lr=1e-2, epochs=60, batch=512, patience=8):
    """Train in place; restore the epoch with the lowest dev EER. ytr/ydev: numpy 0/1 (1 = spoof)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=Ztr.device)
    # balanced: the minority bonafide class (0) weighs as much as spoof (1) in total
    pos_weight = torch.tensor((ytr == 0).sum() / (ytr == 1).sum(), device=Ztr.device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best, best_state, best_epoch, hist, t0 = np.inf, None, -1, [], time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Ztr), generator=gen).to(Ztr.device)
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(Ztr[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        dev_eer = eer(ydev, scores(model, Zdev))
        hist.append({"epoch": ep, "train_loss": total / len(Ztr), "dev_eer": dev_eer})
        if dev_eer < best:
            best, best_state, best_epoch = dev_eer, copy.deepcopy(model.state_dict()), ep
        elif ep - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_dev_eer": best, "epochs_run": len(hist),
            "train_seconds": time.time() - t0, "history": hist}
