from pathlib import Path

src = Path("exp3_noniid_video_v14.py")
dst = Path("exp3_noniid_video_v15.py")

assert not dst.exists(), dst

s = src.read_text(encoding="utf-8-sig")

start = s.index("def run_fedavg(")
end = s.index("def run_fedst(", start)

f = s[start:end]

def rep(old, new):
    global f
    assert f.count(old) == 1, (old, f.count(old))
    f = f.replace(old, new)

rep(
    'else ("SCAFFOLD" if args.method == "scaffold" else "FedAvg")',
    '''else "SCAFFOLD" if args.method == "scaffold"
        else "FedNova" if args.method == "fednova"
        else "FedAvg"'''
)

rep(
    '    is_scaffold = args.method == "scaffold"',
    '''    is_scaffold = args.method == "scaffold"
    is_fednova = args.method == "fednova"

    if is_fednova:
        if args.resume:
            raise ValueError("FedNova resume not supported")

        if args.weight_decay != 0:
            raise ValueError("FedNova requires zero weight decay")

        zero_control = init_controls(model)

        # One int64 successful-step count per client.
        uplink_ref += 8 * args.clients / (1024 ** 2)'''
)

rep(
    '        client_losses = []',
    '''        client_losses = []
        client_steps = []'''
)

rep(
    '            elif args.method == "fedprox":',
    '''            elif is_fednova:

                loss, _, steps = train_client_scaffold(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    zero_control,
                    zero_control,
                )

                client_steps.append(steps)

                print(f"FedNova successful steps: {steps}")

            elif args.method == "fedprox":'''
)

rep(
    '''        else:
            fedavg_parameter_aggregate(
                model,
                client_params,
                client_sizes,
            )''',
    '''        elif is_fednova:

            tau_eff = fednova_aggregate(
                model,
                global_params,
                client_params,
                client_sizes,
                client_steps,
            )

            print(f"FedNova effective steps: {tau_eff:.6f}")

            with open(
                output_dir / "fednova_steps.csv",
                "a",
                newline="",
                encoding="utf-8",
            ) as log:

                writer = csv.writer(log)

                if r == 1:
                    writer.writerow([
                        "round", "client", "samples",
                        "successful_steps", "tau_eff"
                    ])

                for k, (n, t) in enumerate(
                    zip(client_sizes, client_steps)
                ):
                    writer.writerow([
                        r, k + 1, n, t, tau_eff
                    ])

        else:
            fedavg_parameter_aggregate(
                model,
                client_params,
                client_sizes,
            )'''
)

rep(
    '        downlink_mib = uplink_ref',
    '''        downlink_mib = (
            full_param_mb * args.clients
            if is_fednova else uplink_ref
        )'''
)

rep(
    '''        if is_scaffold:
            checkpoint = {''',
    '''        if is_fednova:
            checkpoint = {
                "round": r,
                "model_state_dict": model.state_dict(),
                "best_top1": best_top1,
                "args": vars(args),
                "client_steps": client_steps,
                "tau_eff": tau_eff,
            }

            tmp = output_dir / "latest.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(output_dir / "latest.pt")

        if is_scaffold:
            checkpoint = {'''
)

s = s[:start] + f + s[end:]

s = "from fednova_v1 import fednova_aggregate\n" + s

old = 'choices=["fedavg", "fedprox", "fedst", "scaffold"]'
assert s.count(old) == 1

s = s.replace(
    old,
    'choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova"]'
)

old = 'if args.method in {"fedavg", "fedprox", "scaffold"}:'
assert s.count(old) == 1

s = s.replace(
    old,
    'if args.method in {"fedavg", "fedprox", "scaffold", "fednova"}:'
)

compile(s, str(dst), "exec")

dst.write_text(s, encoding="utf-8")

print("V15 FEDNOVA INTEGRATION PASSED")
print("V14 AND PREVIOUS RESULTS PRESERVED")
