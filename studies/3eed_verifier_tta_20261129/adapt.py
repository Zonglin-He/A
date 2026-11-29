"""Independent-ray preference filtering and a single episodic head update."""
import numpy as np
import torch
from torch.nn import functional as F

ARMS = ("Frozen", "Entropy", "Consistency", "Preference", "Observable")
GATES = ((4, .03), (6, .05), (8, .075))
STEPS = (.001, .01, .05, .20)


def preferences(row, cap=13):
    ordinary = np.zeros((cap, cap), bool)
    robust = np.zeros((len(GATES), cap, cap), bool)
    equivalent = 0
    z = np.asarray(row["ray_measure"])
    if not len(z):
        return ordinary, robust, equivalent
    depth = np.asarray(row["ray_depth"])
    hit = depth > 0.
    residual = np.where(hit, np.minimum(np.abs(depth-z)/row["cap"], 1.), 1.)
    folds = np.asarray(row["folds"])
    chosen = np.flatnonzero(row["primary"])
    for ii, i in enumerate(chosen):
        for j in chosen[ii+1:]:
            delta = residual[j] - residual[i]
            if np.array_equal(hit[i], hit[j]) and np.all(np.abs(depth[i]-depth[j]) <= 1.e-8):
                equivalent += 1
                continue
            margin = delta.mean()
            if abs(margin) <= 1.e-12:
                continue
            a, b = (i, j) if margin > 0. else (j, i)
            ordinary[a, b] = True
            distinguish = ((hit[i] != hit[j]) | (np.abs(depth[i]-depth[j]) >= .10))
            reliable = distinguish & (np.minimum(residual[i], residual[j]) < .50)
            oriented = delta if margin > 0. else -delta
            groups = [oriented[reliable & (folds == f)] for f in (0, 1)]
            if any(len(group) < 2 or group.mean() <= 0. for group in groups):
                continue
            if (oriented[reliable] > 0.).mean() < 2/3:
                continue
            for level, (n, gap) in enumerate(GATES):
                robust[level, a, b] = reliable.sum() >= n and abs(margin) >= gap
    return ordinary, robust, equivalent


def pack_pairs(rows):
    ordinary, robust, equal = zip(*(preferences(row) for row in rows), strict=True)
    return np.stack(ordinary), np.stack(robust, axis=1), np.asarray(equal)


def gradient(z, original, valid, eligible, *, arm, augmented=None, pairs=None):
    """Use the exact frozen logits as offsets for the 64 affine weight increments."""
    features = torch.as_tensor(z, dtype=torch.float64)
    scores = torch.as_tensor(original, dtype=torch.float64)
    mask = torch.as_tensor(valid)
    active = torch.as_tensor(eligible)
    offset = torch.zeros((len(z), 64), dtype=torch.float64, requires_grad=True)
    changes = (features*offset[:, None]).sum(-1)
    logits = (scores+changes).masked_fill(~mask, -1.e4)
    if arm == "Entropy":
        logp = logits.log_softmax(1)
        per_query = -(logp.exp()*logp).sum(1)
    elif arm == "Consistency":
        noisy_z, noisy_s = (torch.as_tensor(t, dtype=torch.float64) for t in augmented)
        teacher = scores.masked_fill(~mask, -1.e4).softmax(1)
        noisy = (noisy_s+(noisy_z*offset[:, None]).sum(-1)).masked_fill(~mask, -1.e4)
        per_query = -(teacher*noisy.log_softmax(1)).sum(1)
    else:
        assert arm in ("Preference", "Observable")
        compare = torch.as_tensor(pairs) & mask[:, :, None] & mask[:, None, :]
        difference = logits[:, :, None]-logits[:, None, :]
        per_query = (F.softplus(-difference)*compare).sum((1, 2))/compare.sum((1, 2)).clamp(min=1)
    return torch.autograd.grad(per_query[active].sum(), offset)[0].numpy()


def choose(scores, valid, threshold, displacement=None, rate=0.):
    scores = scores if displacement is None else scores - rate*displacement
    alternatives = np.where(valid[:, 1:], scores[:, 1:], -np.inf)
    best = alternatives.argmax(1)
    gain = alternatives[np.arange(len(best)), best]
    return np.where(gain > threshold, best+1, 0)


def displacements(rows, state, ordinary, robust, level):
    valid = state["valid"]
    use = np.array([r["route"] == "C_ray" for r in rows]) & (valid.sum(1) > 1)
    z, scores = state["z"], state["scores"]
    relative = z - z[:, :1]
    aug = (state["aug_z"]-state["aug_z"][:, :1], state["aug_scores"])
    gradients = {
        name: gradient(relative, scores, valid, use, arm=name, augmented=aug,
                       pairs={"Observable": robust[level], "Preference": ordinary}.get(name))
        for name in ARMS[1:]
    }
    update = {name: np.linalg.norm(g, axis=1) > 1.e-12 for name, g in gradients.items()}
    shift = {name: np.einsum("nkd,nd->nk", relative, g) for name, g in gradients.items()}
    return shift, update, gradients


def reliability(pairs, truth, rows, cohort):
    n_pairs = pairs.sum((1, 2))
    diff = truth[:, :, None]-truth[:, None, :]
    decisive = pairs & (np.abs(diff) > .01)
    count = decisive.sum((1, 2))
    correct = (decisive & (diff > 0.)).sum((1, 2))
    used = (n_pairs > 0) & cohort
    known = (count > 0) & cohort
    return dict(
        views=int(cohort.sum()), supported_views=int(used.sum()),
        supported_queries=len({r["uid"] for r, good in zip(rows, used, strict=True) if good}),
        pairs=int(n_pairs[cohort].sum()), decisive_pairs=int(count[cohort].sum()),
        decisive_views=int(known.sum()),
        pair_accuracy=float(correct[cohort].sum()/count[cohort].sum()) if known.any() else None,
        query_mean_accuracy=float(np.mean(correct[known]/count[known])) if known.any() else None,
    )
