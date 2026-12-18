from pathlib import Path

src = Path("exp3_noniid_video_v13.py")
dst = Path("exp3_noniid_video_v14.py")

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
    'else "FedAvg"',
    'else ("SCAFFOLD" if args.method == "scaffold" else "FedAvg")'
)

rep(
    '    metrics_path = (',
    '''    is_scaffold = args.method == "scaffold"

    if is_scaffold:
        if args.resume:
            raise ValueError("SCAFFOLD resume not supported yet")

        server_control = init_controls(model)

        client_controls = [
            init_controls(model)
            for _ in range(args.clients)
        ]

        control_mib = sum(
            t.numel() * t.element_size()
            for t in server_control.values()
        ) / (1024 ** 2)

        uplink_ref += control_mib * args.clients

    metrics_path = ('''
)

rep(
    '            if args.method == "fedprox":',
    '''            if is_scaffold:

                loss, new_control, steps = train_client_scaffold(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    server_control,
                    client_controls[k],
                )

                client_controls[k] = new_control

                print(f"SCAFFOLD successful steps: {steps}")

            elif args.method == "fedprox":'''
)

rep(
    '''        fedavg_parameter_aggregate(
            model,
            client_params,
            client_sizes,
        )''',
    '''        if is_scaffold:

            fedavg_parameter_aggregate(
                model,
                client_params,
                [1] * args.clients,
            )

            with torch.no_grad():
                for name in server_control:
                    server_control[name].zero_()

                    for ci in client_controls:
                        server_control[name].add_(
                            ci[name],
                            alpha=1.0 / args.clients
                        )

        else:
            fedavg_parameter_aggregate(
                model,
                client_params,
                client_sizes,
            )'''
)

rep(
    '        total_reduction = 0.0',
    '''        fedavg_total = (
            2 * full_param_mb * args.clients
        )

        total_reduction = 100.0 * (
            1.0 - total_mib / fedavg_total
        )'''
)

rep(
    '''    return {
        "method":''',
    '''        if is_scaffold:
            checkpoint = {
                "round": r,
                "model_state_dict": model.state_dict(),
                "server_control": server_control,
                "client_controls": client_controls,
                "best_top1": best_top1,
                "args": vars(args),
            }

            tmp = output_dir / "latest.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(output_dir / "latest.pt")

    return {
        "method":'''
)

s = s[:start] + f + s[end:]

s = (
    "from scaffold_v1 import "
    "init_controls, train_client_scaffold\n"
    + s
)

old = '''choices=[
            "fedavg",
            "fedprox",
            "fedst",
        ]'''
assert s.count(old) == 1

s = s.replace(
    old,
    'choices=["fedavg", "fedprox", "fedst", "scaffold"]'
)

old = 'if args.method in {"fedavg", "fedprox"}:'
assert s.count(old) == 1

s = s.replace(
    old,
    'if args.method in {"fedavg", "fedprox", "scaffold"}:'
)

compile(s, str(dst), "exec")

dst.write_text(s, encoding="utf-8")

print("V14 SCAFFOLD INTEGRATION PASSED")
print("V13 AND PREVIOUS RESULTS PRESERVED")
