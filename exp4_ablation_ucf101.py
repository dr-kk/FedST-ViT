import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

import exp2b_fedstvit_stageprotected_ucf101 as base
import exp3_noniid_ucf101 as exp3


def restore(model, state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(state[n].to(p.device, dtype=p.dtype))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--variant", choices=["stu", "stu_acb"], required=True)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-frames", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--fixed-gamma", type=float, default=0.60)
    ap.add_argument("--eta-b", type=float, default=0.35)
    ap.add_argument("--eta-q", type=float, default=0.45)
    ap.add_argument("--eta-h", type=float, default=0.20)
    ap.add_argument("--gamma-min", type=float, default=0.25)
    ap.add_argument("--gamma-max", type=float, default=0.65)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    base.seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()

    train_ds = base.UCF101Dataset(a.root, a.splits, True, 1, a.num_frames, transform)
    val_ds = base.UCF101Dataset(a.root, a.splits, False, 1, a.num_frames, transform)
    parts = exp3.dirichlet_partition(train_ds, a.clients, a.beta, a.seed, min_client_samples=100)

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    exp3.save_partition_report(out / "partition_summary.csv", train_ds, parts)

    model = swin3d_t(weights=weights)
    model.head = nn.Linear(model.head.in_features, 101)
    model = model.to(device)

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                            num_workers=a.workers, pin_memory=(device.type == "cuda"))

    groups = base.build_group_map(model)
    costs = base.group_costs_bytes(model, groups)
    full_bytes = sum(costs.values())
    fedavg_ref = full_bytes * a.clients / (1024 ** 2)

    csv_path = out / "round_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "round","mean_client_loss","val_loss","top1","top5",
            "uplink_mb","fedavg_ref_mb","comm_reduction_pct","cumulative_uplink_mb"
        ])

    best, cumulative = -1.0, 0.0

    print("="*88)
    print("Exp-4 FedST-ViT Ablation")
    print(f"Variant={a.variant} | beta={a.beta} | clients={a.clients} | rounds={a.rounds}")
    print("="*88)

    for r in range(1, a.rounds + 1):
        print(f"\n{'='*88}\nRound {r}/{a.rounds}\n{'='*88}")
        global_state = base.clone_named_parameters(model)
        recs = []

        for k in range(a.clients):
            idx = parts[k]
            cds = Subset(train_ds, idx)
            loader = DataLoader(cds, batch_size=a.batch_size, shuffle=True,
                                num_workers=a.workers, pin_memory=(device.type == "cuda"))
            restore(model, global_state)
            t0 = time.time()
            loss = base.train_client(model, loader, crit, device, a.local_epochs, a.lr, a.weight_decay)
            calib = next(iter(loader))
            resp = base.estimate_stage_responses(model, calib, device)
            updates, utils = base.compute_group_updates_and_utilities(
                model, global_state, groups, resp, a.alpha
            )
            H = exp3.normalized_label_entropy(train_ds, idx, 101)
            Q = float(np.mean(list(utils.values())))
            recs.append({
                "samples":len(cds),"loss":loss,"updates":updates,
                "utilities":utils,"diversity":H,"quality_raw":Q
            })
            print(f"C{k+1}: n={len(cds)} H={H:.3f} Q={Q:.6e} loss={loss:.4f} time={time.time()-t0:.1f}s")

        qn = base.minmax_list([x["quality_raw"] for x in recs])

        for i, rec in enumerate(recs):
            if a.variant == "stu":
                gamma = a.fixed_gamma
            else:
                raw = a.eta_b + a.eta_q * qn[i] + a.eta_h * rec["diversity"]
                gamma = min(a.gamma_max, max(a.gamma_min, raw))

            selected, selected_bytes = base.select_groups_under_budget(
                rec["utilities"], costs, gamma * full_bytes
            )
            rec["gamma"] = gamma
            rec["selected_groups"] = selected
            rec["selected_bytes"] = selected_bytes

        total_n = float(sum(x["samples"] for x in recs))
        omegas = [x["samples"] / total_n for x in recs]  # no HAA

        restore(model, global_state)
        base.apply_sparse_aggregation(model, recs, omegas)
        val = base.evaluate(model, val_loader, crit, device)

        uplink = sum(x["selected_bytes"] for x in recs) / (1024 ** 2)
        reduction = 100.0 * (1.0 - uplink / fedavg_ref)
        cumulative += uplink
        mean_loss = float(np.mean([x["loss"] for x in recs]))

        print("\nRound Results")
        print(f"Top-1={val['top1']:.2f}% | Top-5={val['top5']:.2f}%")
        print(f"Uplink={uplink:.2f} MB | Reduction={reduction:.2f}% | Cum={cumulative:.2f} MB")
        for i, rec in enumerate(recs):
            print(f"  C{i+1}: gamma={rec['gamma']:.3f} selected={rec['selected_bytes']/(1024**2):.2f} MB omega={omegas[i]:.3f}")

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                r, mean_loss, val["loss"], val["top1"], val["top5"],
                uplink, fedavg_ref, reduction, cumulative
            ])

        if val["top1"] > best:
            best = val["top1"]
            torch.save({
                "round":r,"model_state_dict":model.state_dict(),
                "best_top1":best,"variant":a.variant,"args":vars(a)
            }, out / "best.pt")

        del recs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "variant":a.variant,"beta":a.beta,"best_top1":best,
        "cumulative_uplink_mb":cumulative,"fedavg_ref_mb_per_round":fedavg_ref,
        "config":vars(a)
    }
    with open(out / "summary.json","w",encoding="utf-8") as f:
        json.dump(summary,f,indent=2)

    print("\n"+"="*88)
    print(f"EXP-4 COMPLETE | {a.variant} | Best Top-1={best:.2f}% | Cum uplink={cumulative:.2f} MB")
    print(f"Output: {out.resolve()}")
    print("="*88)


if __name__ == "__main__":
    main()
