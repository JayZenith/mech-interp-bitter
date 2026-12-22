"""Teach Qwen to reconstruct operands from frozen numerical-encoder embeddings."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import Adafactor, AutoModelForCausalLM, AutoTokenizer

from offline_papers import write_json
from scale_train import MODELS, float_packet, read
from scale_corpus import OUT


class Projection(nn.Module):
    def __init__(self, encoder_width, qwen_width):
        super().__init__()
        self.linear = nn.Linear(encoder_width, qwen_width, bias=False)

    def forward(self, x):
        return self.linear(x)


def atomic_save(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def make_items(rows, encoder, device):
    items = []
    encoder.eval()
    with torch.inference_mode():
        for case, example in rows:
            for kind, values, packet_kind in (("activation", example["x"], 0),
                                               ("weight", example["w"], 1)):
                packet = float_packet(values, packet_kind).to(device)
                target = torch.zeros(64, dtype=torch.float32)
                mask = torch.zeros(64, dtype=torch.bool)
                target[:len(values)] = torch.tensor(values, dtype=torch.float32)
                mask[:len(values)] = True
                items.append({
                    "group": case["id"],
                    "kind": kind,
                    "z": encoder(packet).cpu().float(),
                    "target": target,
                    "mask": mask,
                    "length": len(values),
                })
    return items


def standardize(items, stats=None):
    if stats is None:
        stats = {}
        for kind in ("activation", "weight"):
            selected = [e for e in items if e["kind"] == kind]
            y = torch.stack([e["target"] for e in selected])
            mask = torch.stack([e["mask"] for e in selected]).float()
            count = mask.sum(0).clamp_min(1)
            mean = (y * mask).sum(0) / count
            var = (((y - mean) * mask).square().sum(0) / count)
            std = var.sqrt().clamp_min(1e-7)
            std[count == 1] = 1.0
            stats[kind] = (mean, std)
    for e in items:
        mean, std = stats[e["kind"]]
        e["target_norm"] = (e["target"] - mean) / std
    return stats


def build_prompts(tokenizer, device):
    result = {}
    for kind in ("activation", "weight"):
        for length in (1, 64):
            text = (f"Decode the ordered {length}-element {kind} vector from its numerical "
                    "encoder embedding. Recover the original float values.")
            result[(kind, length)] = torch.tensor(tokenizer.encode(text, add_special_tokens=True),
                                                  dtype=torch.long, device=device)
    return result


def qwen_forward(model, projection, readout, items, prompts, device,
                 condition="exact", replacement=None):
    embed = model.get_input_embeddings()
    seqs = []
    for i, e in enumerate(items):
        z = e["z"]
        if condition == "withheld":
            z = torch.zeros_like(z)
        elif condition == "shuffled":
            z = replacement[i]["z"]
        prompt = embed(prompts[(e["kind"], e["length"])])
        numerical = projection(z.to(device)).unsqueeze(0)
        seqs.append(torch.cat([prompt.float(), numerical.float()], dim=0))
    ends = torch.tensor([len(x) - 1 for x in seqs], device=device)
    batch = nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(dtype=embed.weight.dtype)
    hidden = model.model(inputs_embeds=batch, use_cache=False).last_hidden_state
    states = hidden[torch.arange(len(seqs), device=device), ends].float()
    return readout(states)


def shuffled_donors(items, seed=1209):
    rng = random.Random(seed)
    result = []
    for e in items:
        candidates = [x for x in items if x["group"] != e["group"] and
                      x["kind"] == e["kind"] and x["length"] == e["length"]]
        result.append(rng.choice(candidates))
    return result


def vector_errors(pred, items, stats):
    pred = pred.detach().cpu().float()
    ys = torch.stack([e["target"] for e in items])
    mask = torch.stack([e["mask"] for e in items]).float()
    scales = torch.stack([stats[e["kind"]][1] for e in items])
    nrmse = ((((pred - ys) / scales).square() * mask).sum(dim=1) / mask.sum(1)).sqrt().numpy()
    mae = (((pred - ys).abs() * mask).sum(dim=1) / mask.sum(1)).numpy()
    return nrmse, mae, pred.numpy(), ys.numpy(), mask.numpy().astype(bool)


def unstandardize(pred, items, stats):
    means = torch.stack([stats[e["kind"]][0] for e in items])
    scales = torch.stack([stats[e["kind"]][1] for e in items])
    return pred.detach().cpu().float() * scales + means


@torch.inference_mode()
def evaluate_qwen(model, projection, readout, items, prompts, stats, device, batch_size=8):
    model.eval(); projection.eval(); readout.eval()
    donors = shuffled_donors(items)
    out = {}
    for condition in ("exact", "shuffled", "withheld"):
        preds = []
        for i in range(0, len(items), batch_size):
            b = items[i:i + batch_size]
            d = donors[i:i + batch_size] if condition == "shuffled" else None
            preds.append(qwen_forward(model, projection, readout, b, prompts, device,
                                      condition, d).cpu())
        pred = unstandardize(torch.cat(preds), items, stats)
        nrmse, mae, values, targets = vector_errors(pred, items, stats)
        mask = torch.stack([e["mask"] for e in items]).numpy()
        out[condition] = {"nrmse": nrmse, "mae": mae, "values": values,
                          "targets": targets, "mask": mask}
    return out


def train_encoder_probe(train, dev, test, stats, device, patience=12):
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(1026, 512), nn.GELU(), nn.Linear(512, 64))

        def forward(self, z, kind):
            k = torch.nn.functional.one_hot(kind, 2).float()
            return self.net(torch.cat([z.float(), k], dim=-1))

    def kind_ids(items):
        return torch.tensor([0 if e["kind"] == "activation" else 1 for e in items], device=device)

    def targets(items):
        return torch.stack([e["target_norm"] for e in items]).to(device)

    def masks(items):
        return torch.stack([e["mask"] for e in items]).to(device).float()

    def eval_loss(model, items):
        model.eval()
        with torch.no_grad():
            p = model(torch.stack([e["z"] for e in items]).to(device), kind_ids(items))
            mask = masks(items)
            return float(((p - targets(items)).square() * mask).sum() / mask.sum())

    probe = Probe().to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    best, stale, best_state = float("inf"), 0, None
    epoch = 0
    while stale < patience:
        epoch += 1
        probe.train()
        order = torch.randperm(len(train))
        for ix in order.split(32):
            b = [train[i] for i in ix.tolist()]
            z = torch.stack([e["z"] for e in b]).to(device)
            y = targets(b)
            opt.zero_grad(set_to_none=True)
            mask = masks(b)
            loss = ((probe(z, kind_ids(b)) - y).square() * mask).sum() / mask.sum()
            loss.backward(); opt.step()
        score = eval_loss(probe, dev)
        if score < best - 1e-6:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
        else:
            stale += 1
    probe.load_state_dict(best_state); probe.eval()
    result = {}
    donors = shuffled_donors(test)
    for condition in ("exact", "shuffled", "withheld"):
        pred = []
        with torch.no_grad():
            for i in range(0, len(test), 32):
                b = test[i:i + 32]
                zs = []
                for j, e in enumerate(b):
                    if condition == "exact": z = e["z"]
                    elif condition == "withheld": z = torch.zeros_like(e["z"])
                    else: z = donors[i + j]["z"]
                    zs.append(z)
                pred.append(probe(torch.stack(zs).to(device), kind_ids(b)).cpu())
        errors = vector_errors(unstandardize(torch.cat(pred), test, stats), test, stats)
        result[condition] = {"mean_normalized_rmse": float(errors[0].mean()),
                             "mean_absolute_error": float(errors[1].mean())}
    return {"best_dev_mse": best, "epochs": epoch, "results": result}


def metrics_and_ci(evaluated, items, seed=19):
    result = {}
    for condition, x in evaluated.items():
        mask = x["mask"]
        err = np.abs(x["values"] - x["targets"])
        result[condition] = {
            "normalized_rmse": float(x["nrmse"].mean()),
            "mean_absolute_error": float(x["mae"].mean()),
            "scalar_within_tolerance": float(((err <= np.maximum(1e-6,
                np.abs(x["targets"]) * 1e-3)) & mask).sum() / mask.sum()),
            "scalar_sign_accuracy": float(((np.sign(x["values"]) ==
                np.sign(x["targets"])) & mask).sum() / mask.sum()),
        }
    exact, shuffled, withheld = (evaluated[k]["nrmse"] for k in ("exact", "shuffled", "withheld"))
    groups = np.array([e["group"] for e in items])
    unique = np.unique(groups); rng = np.random.default_rng(seed)
    boot_shuffle, boot_withheld = [], []
    d1, d2 = shuffled - exact, withheld - exact
    for _ in range(5000):
        picked = rng.choice(unique, len(unique), replace=True)
        ix = np.concatenate([np.flatnonzero(groups == g) for g in picked])
        boot_shuffle.append(float(d1[ix].mean()))
        boot_withheld.append(float(d2[ix].mean()))
    result["shuffled_minus_exact_nrmse"] = float(d1.mean())
    result["shuffled_minus_exact_group_bootstrap_95ci"] = [float(x) for x in np.quantile(boot_shuffle, [.025, .975])]
    result["withheld_minus_exact_nrmse"] = float(d2.mean())
    result["withheld_minus_exact_group_bootstrap_95ci"] = [float(x) for x in np.quantile(boot_withheld, [.025, .975])]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=18)
    ap.add_argument("--patience", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(8); torch.manual_seed(917); random.seed(917)
    device = torch.device("cuda")
    model_id = MODELS["large"]
    revision = (OUT / "qwen17.revision").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager").to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters(): p.requires_grad_(True)

    enc_state = torch.load(OUT.parent / "ops/frozen-bilinear/model.pt", map_location="cpu", weights_only=True)["encoder"]
    width = enc_state["3.weight"].shape[0]
    encoder = nn.Sequential(nn.Linear(448, 64), nn.GELU(), nn.Linear(64, width), nn.LayerNorm(width))
    encoder.load_state_dict(enc_state); encoder.to(device).eval()
    for p in encoder.parameters(): p.requires_grad_(False)

    train = make_items(read("train"), encoder, device)
    dev = make_items(read("dev"), encoder, device)
    test = make_items(read("test"), encoder, device)
    stats = standardize(train)
    standardize(dev, stats); standardize(test, stats)
    prompts = build_prompts(tokenizer, device)
    probe = train_encoder_probe(train, dev, test, stats, device)

    projection = Projection(width, model.config.hidden_size).to(device)
    readout = nn.Linear(model.config.hidden_size, 64).to(device)
    params = list(model.parameters()) + list(projection.parameters()) + list(readout.parameters())
    optimizer = Adafactor(params, lr=5e-5, relative_step=False,
        scale_parameter=False, warmup_init=False, weight_decay=1e-3)
    outdir = OUT / "reconstruct-1p7b"; outdir.mkdir(exist_ok=True)
    best_path, resume_path = outdir / "best.pt", outdir / "resume.pt"
    history = []; epoch = 0; stale = 0; best_dev = float("inf")
    next_batch = 0; saved_order = None; running = []
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        assert state["revision"] == revision
        model.load_state_dict(state["model"]); projection.load_state_dict(state["projection"])
        readout.load_state_dict(state["readout"]); optimizer.load_state_dict(state["optimizer"])
        epoch, next_batch, saved_order = state["epoch"], state["next_batch"], state["order"]
        stale, best_dev, history, running = state["stale"], state["best_dev"], state["history"], state["running"]

    dev_donors = shuffled_donors(dev)
    while stale < args.patience:
        if saved_order is None:
            epoch += 1; order = torch.randperm(len(train)); next_batch = 0; running = []
        else:
            order = torch.tensor(saved_order, dtype=torch.long)
        model.train(); projection.train(); readout.train()
        batches = order.split(args.batch_size)
        for bi in range(next_batch, len(batches)):
            batch = [train[i] for i in batches[bi].tolist()]
            z = torch.stack([e["z"] for e in batch]).to(device)
            y = torch.stack([e["target_norm"] for e in batch]).to(device)
            mask = torch.stack([e["mask"] for e in batch]).to(device).float()
            pred = qwen_forward(model, projection, readout, batch, prompts, device)
            loss = ((pred - y).square() * mask).sum() / mask.sum()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step(); running.append(float(loss.detach()))
            print(json.dumps({"epoch": epoch, "batch": bi + 1, "batches": len(batches),
                "train_mse": running[-1], "gpu_allocated_gb": torch.cuda.memory_allocated() / 1e9,
                "gpu_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)
            if (bi + 1) % args.save_every == 0 or bi + 1 == len(batches):
                atomic_save(resume_path, {"revision": revision, "model": model.state_dict(),
                    "projection": projection.state_dict(), "readout": readout.state_dict(),
                    "optimizer": optimizer.state_dict(), "epoch": epoch, "next_batch": bi + 1,
                    "order": order.tolist(), "stale": stale, "best_dev": best_dev,
                    "history": history, "running": running})

        evaluated = evaluate_qwen(model, projection, readout, dev, prompts, stats, device, args.batch_size)
        summary = metrics_and_ci(evaluated, dev)
        dev_nrmse = summary["exact"]["normalized_rmse"]
        if dev_nrmse < best_dev - 1e-5:
            best_dev, stale = dev_nrmse, 0
            atomic_save(best_path, {"revision": revision, "model": model.state_dict(),
                "projection": projection.state_dict(), "readout": readout.state_dict(),
                "epoch": epoch, "dev": summary})
        else:
            stale += 1
        row = {"epoch": epoch, "train_mse": float(np.mean(running)), "dev": summary,
               "best_dev_normalized_rmse": best_dev, "stale_evaluations": stale,
               "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        history.append(row); print(json.dumps(row), flush=True)
        saved_order = None; next_batch = 0; running = []
        atomic_save(resume_path, {"revision": revision, "model": model.state_dict(),
            "projection": projection.state_dict(), "readout": readout.state_dict(),
            "optimizer": optimizer.state_dict(), "epoch": epoch, "next_batch": 0,
            "order": None, "stale": stale, "best_dev": best_dev,
            "history": history, "running": []})

    state = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"]); projection.load_state_dict(state["projection"])
    readout.load_state_dict(state["readout"])
    qwen_test = evaluate_qwen(model, projection, readout, test, prompts, stats, device, args.batch_size)
    result = {"task": "reconstruct 64 FP32 activation/weight operands from frozen encoder embeddings",
        "model": model_id, "revision": revision, "train_vectors": len(train),
        "dev_vectors": len(dev), "test_vectors": len(test), "values_per_vector": 64,
        "frozen": ["pretrained bilinear numerical encoder"],
        "trained": ["all Qwen3-1.7B parameters", "linear numerical-to-Qwen projection", "64-value numeric readout"],
        "selected_epoch": state["epoch"], "qwen_test": metrics_and_ci(qwen_test, test),
        "encoder_only_probe": probe, "validation_history": history,
        "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    write_json(outdir / "heldout.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
