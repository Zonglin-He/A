"""Calibrate on Waymo alone, predict both targets blind, then score offline."""
import argparse
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np
import torch

from banks import RUN, VERIFIER_RUN, V2_SOURCE, code, configure, digest, load, read, source_only, write
from adapt import ARMS, GATES, STEPS, choose, displacements, pack_pairs, reliability
from eval_minimal_verifier import development_labels, external_labels
from score_paradigms import ious
from cache_mono import guard
from provenance import retain

CODE = ("PROTOCOL_ZH.md", "observations.py", "banks.py", "adapt.py", "run_tta.py")


def model():
    from run_qwen_3eed import S5_REGISTRATION, checked_file, registered_predictor
    from s5_paper_entry import _verifier

    registration = read(S5_REGISTRATION)
    assert registration["method"] == "s5_pass"
    args = registered_predictor(registration).keywords
    lock = read(checked_file(registration["method_lock"]))
    return _verifier(args["checkpoint"], args["cap"]), args["threshold"], dict(
        registration=digest(S5_REGISTRATION), checkpoint=lock["checkpoint"]["sha256"], cap=args["cap"])


@torch.no_grad()
def head_state(network, data):
    torch.set_float32_matmul_precision("high")
    if network.rank[-1].weight.shape != (1, 64):
        raise ValueError("The locked verifier must have a 64-dimensional affine readout")
    before = network.rank[-1].weight.detach().clone()
    bias = network.rank[-1].bias.detach().clone()
    x, e, m, a = (torch.as_tensor(data[k], device="cuda") for k in ("nodes", "edges", "valid", "perturbed"))
    received = []

    def capture(_module, args):
        received.append(args[0].detach().cpu().numpy())

    scores, augmented = [], []
    hook = network.rank[-1].register_forward_pre_hook(capture)
    try:
        for start in range(0, len(x), 64):
            sl = slice(start, start+64)
            scores.append(network(x[sl], e[sl], m[sl]).cpu().numpy())
            augmented.append(network(a[sl], e[sl], m[sl]).cpu().numpy())
    finally:
        hook.remove()
    assert torch.equal(before, network.rank[-1].weight) and torch.equal(bias, network.rank[-1].bias)
    return dict(z=np.concatenate(received[::2]), aug_z=np.concatenate(received[1::2]),
                scores=np.concatenate(scores), aug_scores=np.concatenate(augmented), valid=data["valid"])


def roi_truth(rows, labels):
    iou = np.zeros((len(rows), 13), np.float64)
    for i, row in enumerate(rows):
        values = ious(row["boxes"], labels[row["uid"]])
        iou[i, :len(values)] = values
    return iou


def gate_select(robust, truth, rows, calib):
    options = [reliability(bits, truth, rows, calib) for bits in robust]
    eligible = [(r["query_mean_accuracy"], r["supported_queries"], -i)
                for i, r in enumerate(options)
                if r["supported_queries"] >= 30 and r["query_mean_accuracy"] is not None]
    return (-max(eligible)[2] if eligible else 0), options, bool(eligible)


def split(recording):
    return int(sha256(f"verifier-tta-waymo-v1|{recording}".encode()).hexdigest()[:16], 16) % 3 != 0


def selected_iou(iou, indices):
    return iou[np.arange(len(iou)), indices]


def source_metrics(iou, indices, initial, update, mask):
    chosen = selected_iou(iou, indices)[mask]
    base = selected_iou(iou, initial)[mask]
    return dict(n=len(base), miou=100*float(chosen.mean()), acc50=100*float((chosen>.5).mean()),
                delta_miou=100*float((chosen-base).mean()),
                delta_acc50=100*float(((chosen>.50).astype(int)-(base>.50)).mean()),
                update=int((update & mask).sum()), changes=int(((indices != initial) & mask).sum()))


def calibrate():
    source_only()
    configure()
    started = perf_counter()
    rows, data, bank = load("waymo")
    assert len(rows) == 3840
    network, threshold, pins = model()
    state = head_state(network, data)
    roster = V2_SOURCE/"val-rows-private.json"
    assert digest(roster) == bank["inputs"]["roster"]
    references = read(roster)
    assert [r["uid"] for r in rows] == [r["uid"] for r in references for _ in range(5)]
    iou = roi_truth(rows, {r["uid"]: r["box"] for r in references})
    info = {r["uid"]: r["recording"] for r in references}
    use = np.asarray([split(info[r["uid"]]) for r in rows])
    clean = np.asarray([r["mode"] == 0 for r in rows])
    ordinary, robust, equal = pack_pairs(rows)
    gate, options, fulfilled = gate_select(robust, iou, rows, use)
    shift, updated, _ = displacements(rows, state, ordinary, robust, gate)
    valid, scores = state["valid"], state["scores"]
    original = choose(scores, valid, threshold)
    tuning = {}
    indices = {"Frozen": original}
    for name in ARMS[1:]:
        predicted = [choose(scores, valid, threshold, shift[name], lr) for lr in STEPS]
        metrics = [source_metrics(iou, change, original, updated[name], use) for change in predicted]
        best = max(range(len(STEPS)), key=lambda i: (metrics[i]["miou"], -STEPS[i]))
        tuning[name] = dict(lr=STEPS[best], grid=dict(zip(map(str, STEPS), metrics, strict=True)))
        indices[name] = predicted[best]
    zeros = np.zeros(len(rows), bool)
    scopes = dict(calibration=use, check=~use, check_clean=~use&clean, check_degraded=~use&~clean)
    tables = {k: {name: source_metrics(iou, chosen, original, updated.get(name, zeros), mask)
                  for name, chosen in indices.items()} for k, mask in scopes.items()}
    evidence = {k: dict(Preference=reliability(ordinary, iou, rows, mask),
                        Observable=reliability(robust[gate], iou, rows, mask),
                        recordings=len({info[r["uid"]] for r, active in zip(rows, mask, strict=True) if active}),
                        equivalent_pairs=int(equal[mask].sum())) for k, mask in scopes.items()}
    out = dict(source_only=True, code=code(CODE), model=pins, threshold=threshold, gate=gate,
               gate_params=GATES[gate], gate_coverage_met=fulfilled, gate_options=options,
               calibration=tuning, source_metrics=tables, source_reliability=evidence,
               source_bank=digest(RUN/"waymo-bank-seal.json"), seconds=perf_counter()-started)
    write(RUN/"calibration-lock.json", out)
    print("SOURCE", gate, {k: v["lr"] for k, v in tuning.items()},
          evidence["check"], tables["check"], flush=True)


def target():
    sys.addaudithook(guard)
    configure()
    plan = RUN/"calibration-lock.json"
    lock = read(plan)
    assert lock["code"] == code(CODE) and lock["source_only"]
    network, threshold, pins = model()
    assert threshold == lock["threshold"] and pins == lock["model"]
    for scope in ("development", "mono"):
        begin = perf_counter()
        rows, data, bank = load(scope)
        assert bank["inputs"]["calibration"] == digest(plan)
        state = head_state(network, data)
        ordinary, robust, equal = pack_pairs(rows)
        shift, update, gradients = displacements(rows, state, ordinary, robust, lock["gate"])
        scores, valid = state["scores"], state["valid"]
        picks = {"Frozen": choose(scores, valid, threshold)}
        for name in ARMS[1:]:
            picks[name] = choose(scores, valid, threshold, shift[name], lock["calibration"][name]["lr"])

        old = VERIFIER_RUN/"passed-stack"/f"{scope}-predictions-private.json"
        old_seal = VERIFIER_RUN/"passed-stack"/f"{scope}-seal.json"
        seal = read(old_seal)
        assert bank["inputs"]["frozen_reference"] == digest(old_seal) and digest(old) == seal["payload"]
        expected = {x["uid"]: x for x in read(old)}
        assert len(expected) == len(rows)
        result = []
        for i, row in enumerate(rows):
            reference = expected[row["uid"]]
            assert row["ids"] == np.flatnonzero(retain(reference["pool"])[:, 1]).tolist()
            assert row["boxes"] == [reference["pool"][j]["box"] for j in row["ids"]], row["uid"]
            assert row["ids"][picks["Frozen"][i]] == reference["choice"]["S5-pass"], row["uid"]
            result.append(dict(uid=row["uid"], target=row["target"], route=row["route"], boxes=row["boxes"],
                               chosen={a: int(v[i]) for a, v in picks.items()},
                               update={a: bool(v[i]) for a, v in update.items()},
                               gradient_norm={a: float(np.linalg.norm(g[i])) for a, g in gradients.items()},
                               preference=np.argwhere(ordinary[i]).tolist(),
                               observable=np.argwhere(robust[lock["gate"], i]).tolist(), equivalent=int(equal[i]),
                               held_rays=len(row["ray_measure"])))
        payload = RUN/f"{scope}-predictions-private.json"
        write(payload, result)
        write(RUN/f"{scope}-prediction-seal.json", dict(
            n=len(result), payload=digest(payload), calibration=digest(plan), bank=digest(RUN/f"{scope}-bank-seal.json"),
            code=code(CODE), labels_read=False, exact_frozen_choices=len(result), seconds=perf_counter()-begin,
        ))
        print("SEALED", scope, len(result), {k: int(v.sum()) for k, v in update.items()}, flush=True)


def target_stats(rows):
    from evaluate_structure import stat_panel

    panel = stat_panel(rows, ARMS, "Frozen")
    panel["eligible"] = sum(row["route"] == "C_ray" and row["count"] > 1 for row in rows)
    panel["ray_queries"] = sum(row["held_rays"] > 0 for row in rows)
    panel["rays"] = sum(row["held_rays"] for row in rows)
    panel["equivalent_pairs"] = sum(row["equivalent"] for row in rows)
    panel["updates"] = {a: sum(row["update"][a] for row in rows) for a in ARMS[1:]}
    panel["changes"] = {a: sum(row["chosen"][a] != row["chosen"]["Frozen"] for row in rows) for a in ARMS[1:]}
    panel["changed_same_iou"] = {a: sum(row["chosen"][a] != row["chosen"]["Frozen"] and
                                  abs(row["iou"][a] - row["iou"]["Frozen"]) <= 1.e-8 for row in rows) for a in ARMS[1:]}
    truth = np.zeros((len(rows), 13))
    for i, r in enumerate(rows):
        truth[i, :len(r["all_ious"])] = r["all_ious"]
    panel["pairs"] = {}
    for a in ("preference", "observable"):
        masks = np.zeros((len(rows), 13, 13), bool)
        for i, r in enumerate(rows):
            for j, k in r[a]:
                masks[i, j, k] = True
        panel["pairs"][a] = reliability(masks, truth, rows, np.ones(len(rows), bool))
    return panel


def score():
    from shared import setup
    setup()
    torch.set_num_threads(1)
    lock_path = RUN/"calibration-lock.json"
    lock = read(lock_path)
    assert lock["code"] == code(CODE)
    sealed = {}
    for scope in ("development", "mono"):
        payload = RUN/f"{scope}-predictions-private.json"
        seal = read(RUN/f"{scope}-prediction-seal.json")
        assert seal["payload"] == digest(payload) and seal["calibration"] == digest(lock_path)
        assert seal["code"] == code(CODE) and not seal["labels_read"]
        sealed[scope] = read(payload), seal
    result = {}
    original = read(VERIFIER_RUN/"passed-stack/results.json")
    for scope, entries in (("development", development_labels()), ("mono", external_labels())):
        rows, seal = sealed[scope]
        scored = []
        for r in rows:
            target = entries.get(r["uid"])
            if target is not None:
                values = ious(r["boxes"], target["box"])
                fields = {a: float(values[v]) for a, v in r["chosen"].items()}
                scored.append(dict(r, iou=fields, all_ious=values.tolist(),
                                   count=len(values), recording=target["recording"]))
        assert len(scored) == len(entries) == (665 if scope == "development" else 148)
        panel = {"overall": target_stats(scored)}
        for p in sorted({r["target"] for r in scored}):
            panel[p] = target_stats([r for r in scored if r["target"] == p])
        sub = [r for r in scored if r["update"]["Observable"]]
        if sub:
            panel["observable_update_subset"] = target_stats(sub)
        frozen = original["target"][scope]["panel"]["overall"]["metrics"]["S5-pass"]
        assert all(abs(frozen[m]-panel["overall"]["metrics"]["Frozen"][m]) <= 1.e-9 for m in ("miou", "acc50"))
        result[scope] = dict(panels=panel, prediction=seal)
        print("SCORED", scope, panel["overall"]["metrics"], flush=True)
    check = lock["source_reliability"]["check"]["Observable"]["query_mean_accuracy"]
    validation = result["development"]["panels"]["overall"]["metrics"]["Observable"]
    transfer = check is not None and check > .5 and validation["miou_ci"][0] > 0. and validation["delta_acc50"] >= 0.
    write(RUN/"results.json", dict(method="s5_pass", source=lock, target=result,
          labels_after_both_seals=True, extent_transfer_gate=transfer))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("calibrate", "target", "score"))
    dict(calibrate=calibrate, target=target, score=score)[cli.parse_args().phase]()
