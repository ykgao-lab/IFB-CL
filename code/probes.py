"""Post-training linear probes and donor sensitivity on held-out source packets."""

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from objectives import cross_receiver_donor, kl_to_standard_normal
from train import collect_outputs, mean_abs_cross_corr


def probe_scores(model, loader, cfg, device, seed: int) -> dict:
    cache = collect_outputs(model, loader, cfg, device)
    y = cache["labels"].detach().cpu().numpy()
    rx = cache["rx_local"].detach().cpu().numpy()
    txrx = rx * int(y.max() + 1) + y
    indices = np.arange(len(y))
    rng = np.random.default_rng(seed)
    if len(indices) > 10000:
        selected = []
        for group in np.unique(txrx):
            group_indices = indices[txrx == group]
            selected.extend(
                rng.choice(group_indices, size=min(len(group_indices), 500), replace=False).tolist()
            )
        indices = np.asarray(selected, dtype=np.int64)

    train_idx, eval_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=txrx[indices],
    )
    result = {}
    features = {
        "mu_f": cache["mu_f"].detach().float().cpu().numpy(),
        "mu_c": cache["mu_c"].detach().float().cpu().numpy(),
    }
    for branch, values in features.items():
        for target_name, target in (("tx", y), ("rx", rx)):
            probe = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
            )
            probe.fit(values[train_idx], target[train_idx])
            pred = probe.predict(values[eval_idx])
            result[f"{target_name}_probe_{branch}"] = float(accuracy_score(target[eval_idx], pred))

    logvar_f = cache["logvar_f"].detach().float()
    logvar_c = cache["logvar_c"].detach().float()
    mu_f = cache["mu_f"].detach().float()
    mu_c = cache["mu_c"].detach().float()
    result["kl_f_nats"] = float(
        (-0.5 * (1.0 + logvar_f - mu_f.square() - logvar_f.exp()).sum(1)).mean()
    )
    result["kl_c_nats"] = float(
        (-0.5 * (1.0 + logvar_c - mu_c.square() - logvar_c.exp()).sum(1)).mean()
    )
    weight = model.proj.net[0].weight.detach().float()
    d = model.encoder.latent_dim
    result["projection_wc_wf_ratio"] = float(
        weight[:, d:].norm() / weight[:, :d].norm().clamp_min(1e-12)
    )
    zf_norm = (mu_f - mu_f.mean(0)) / mu_f.std(0).clamp_min(1e-6)
    zc_norm = (mu_c - mu_c.mean(0)) / mu_c.std(0).clamp_min(1e-6)
    result["source_mean_abs_cross_corr"] = float((zf_norm.T @ zc_norm / (len(y) - 1)).abs().mean())

    sample_idx = rng.choice(len(y), size=min(4096, len(y)), replace=False)
    zf = torch.as_tensor(features["mu_f"][sample_idx], device=device, dtype=torch.float32)
    zc = torch.as_tensor(features["mu_c"][sample_idx], device=device, dtype=torch.float32)
    perm = torch.as_tensor(rng.permutation(len(sample_idx)), device=device)
    with torch.no_grad():
        h0 = model.proj(torch.cat((zf, zc), dim=1))
        hx = model.proj(torch.cat((zf, zc[perm]), dim=1))
        cosine = torch.nn.functional.cosine_similarity(h0, hx, dim=1)
    result["exchange_sensitivity_delta"] = float(1.0 - cosine.mean().item())
    result["probe_n"] = int(len(indices))
    return result


def held_out_pair_probe(val, test, seed):
    """Post hoc separability of two receivers absent from encoder fitting."""
    rng = np.random.default_rng(seed)
    take = [rng.choice(len(cache["labels"]), 2400, replace=False) for cache in (val, test)]
    labels = np.repeat([0, 1], 2400)
    fit, score = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
    )
    report = {}
    for branch in ("mu_f", "mu_c"):
        x = np.concatenate(
            [cache[branch].float().cpu().numpy()[idx] for cache, idx in zip((val, test), take)]
        )
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        classifier.fit(x[fit], labels[fit])
        report[f"pair_rx_probe_{branch}"] = float(classifier.score(x[score], labels[score]))
    return report


@torch.no_grad()
def source_probes(model, loader, cfg, device, seed):
    cache = collect_outputs(model, loader, cfg, device)
    y, rx = (cache[key].cpu().numpy() for key in ("labels", "rx_local"))
    groups = rx * (1 + y.max()) + y
    rng = np.random.default_rng(seed)
    selected = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        selected.extend(rng.choice(indices, min(len(indices), 500), replace=False))
    selected = np.asarray(selected)
    fit, score = train_test_split(
        selected, test_size=0.2, random_state=seed, stratify=groups[selected]
    )
    result = dict(probe_fit_n=len(fit), probe_score_n=len(score), probe_pool_n=len(y))
    for branch in ("f", "c"):
        mu = cache["mu_" + branch].float()
        features = mu.cpu().numpy()
        for key, labels in (("tx", y), ("rx", rx)):
            clf = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")
            )
            clf.fit(features[fit], labels[fit])
            result[f"{key}_probe_mu_{branch}"] = float(clf.score(features[score], labels[score]))
        result["kl_" + branch + "_nats"] = float(
            kl_to_standard_normal(mu, cache["logvar_" + branch].float())
        )
    result["source_mean_abs_cross_corr"] = mean_abs_cross_corr(
        cache["mu_f"].float(), cache["mu_c"].float()
    )
    ids = rng.choice(len(y), 4096, replace=False)
    fingerprint, auxiliary = (cache[key][ids].float() for key in ("mu_f", "mu_c"))
    domain = torch.as_tensor(rx[ids], device=device)
    donor = cross_receiver_donor(domain, torch.Generator(device=device).manual_seed(seed))
    a = model.interact(fingerprint, auxiliary)
    b = model.interact(fingerprint, auxiliary[donor])

    def distance(u, v):
        return float(1 - nn.functional.cosine_similarity(u.double(), v.double()).mean())

    result["delta_in"] = distance(a, b)
    result["delta_out"] = result["exchange_sensitivity_delta"] = distance(
        model.proj(a), model.proj(b)
    )
    return result
