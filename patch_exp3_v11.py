from pathlib import Path

src = Path("exp3_noniid_ucf101_v10.py")
dst = Path("exp3_noniid_ucf101_v11.py")

if dst.exists():
    raise FileExistsError(dst)

text = src.read_text(encoding="utf-8-sig")

# Modify only FedST training function
a = text.index("def run_fedst(")
b = text.index("def main():", a)

part = text[a:b]

# Preserve CSV history on resume
start = part.index("    with open(\n        metrics_path,")
end = part.index("    cumulative = 0.0", start)

headers = part[start:end]

part = (
    part[:start]
    + "    if args.resume is None:\n"
    + "".join(
        "    " + line if line.strip() else line
        for line in headers.splitlines(keepends=True)
    )
    + part[end:]
)

old = "    for r in range(1, args.rounds + 1):"

new = '''    import random
    import shutil

    start_round = 1
    legacy_resume = False

    if args.resume is not None:

        source = Path(args.resume)
        checkpoint = torch.load(
            source, map_location="cpu",
            weights_only=False
        )

        for key, value in checkpoint["args"].items():
            if key not in {"output", "resume", "rounds"}:
                if vars(args).get(key) != value:
                    raise ValueError(
                        f"Resume configuration mismatch: {key}"
                    )

        completed = int(checkpoint["round"])

        if not 0 < completed < args.rounds:
            raise ValueError("Invalid resume round")

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        for filename in [
            "round_metrics.csv",
            "client_selection.csv",
        ]:
            with open(
                source.parent / filename,
                encoding="utf-8-sig",
                newline=""
            ) as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = [
                    row for row in reader
                    if int(row["round"]) <= completed
                ]

            expected = (
                completed if filename == "round_metrics.csv"
                else completed * args.clients
            )

            if len(rows) != expected:
                raise ValueError("Incomplete CSV history")

            with open(
                output_dir / filename,
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        with open(metrics_path, newline="") as f:
            history = list(csv.DictReader(f))

        cumulative = float(
            history[-1]["cumulative_uplink_mb"]
        )

        best_top1 = float(checkpoint["best_top1"])
        start_round = completed + 1

        shutil.copy2(
            source.parent / "best.pt",
            output_dir / "best.pt"
        )

        legacy_resume = checkpoint.get(
            "legacy_resume", False
        )

        if "rng_state" in checkpoint:
            rng = checkpoint["rng_state"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])

            if device.type == "cuda":
                torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            legacy_resume = True
            print("WARNING: Legacy checkpoint without RNG states")

        print(f"Resuming from round {start_round}")

    for r in range(start_round, args.rounds + 1):'''

assert part.count(old) == 1
part = part.replace(old, new, 1)

# Save latest checkpoint after every completed round
old = "        del client_records"

new = '''        latest = {
            "round": r,
            "model_state_dict": model.state_dict(),
            "best_top1": best_top1,
            "args": vars(args),
            "cumulative_uplink_mb": cumulative,
            "cumulative_downlink_mib": cumulative_downlink,
            "cumulative_total_mib": cumulative_total,
            "legacy_resume": legacy_resume,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state_all()
                    if device.type == "cuda" else []
                ),
            },
        }

        temporary = output_dir / "latest.tmp"
        torch.save(latest, temporary)
        temporary.replace(output_dir / "latest.pt")

        del latest
        del client_records'''

assert part.count(old) == 1
part = part.replace(old, new, 1)

text = text[:a] + part + text[b:]

old = "    args = parser.parse_args()"

new = '''    parser.add_argument("--resume", default=None)

    args = parser.parse_args()

    if args.resume is not None:
        if args.method != "fedst" or args.smoke:
            raise ValueError(
                "Resume currently supports full FedST runs only"
            )'''

assert text.count(old) == 1
text = text.replace(old, new, 1)

dst.write_text(text, encoding="utf-8")

print("V11 PATCH SUCCESSFUL")
print("V10 PRESERVED")
