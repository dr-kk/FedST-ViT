from pathlib import Path

src = Path("exp3_noniid_ucf101_v7.py")
dst = Path("exp3_noniid_ucf101_v8.py")

code = src.read_text(encoding="utf-8-sig")

start = code.index("    if args.smoke:")
end = code.index("    partitions = dirichlet_partition(", start)

code = code[:start] + """    if args.smoke:
        import random
        rng = random.Random(args.seed)

        train_dataset = Subset(
            train_dataset,
            rng.sample(range(len(train_dataset)), min(250, len(train_dataset))),
        )

        val_dataset = Subset(
            val_dataset,
            rng.sample(range(len(val_dataset)), min(50, len(val_dataset))),
        )

        args.rounds = 1

        print("SMOKE MODE ENABLED")
        print("Smoke train:", len(train_dataset))
        print("Smoke validation:", len(val_dataset))

""" + code[end:]

marker = "    seed_everything(args.seed)"
assert code.count(marker) == 1

code = code.replace(marker, """    split_dir = Path(args.splits)

    if split_dir.resolve().name != "ucf101_v2":
        raise ValueError("Corrected ucf101_v2 split required")

    for filename in [
        "trainlist01.txt",
        "vallist01.txt",
        "testlist01.txt",
        "classInd.txt",
        "split_audit.json",
    ]:
        if not (split_dir / filename).is_file():
            raise FileNotFoundError(split_dir / filename)

""" + marker)

start = code.index("    if args.output is None:")
end = code.index("    save_partition_report(", start)

code = code[:start] + """    if args.output is None:
        raise ValueError("Explicit --output required")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=False)

""" + code[end:]

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("RANDOM SMOKE SAMPLING ENABLED")
print("SPLIT VALIDATION ENABLED")
print("OVERWRITE PROTECTION ENABLED")
print("V8 TRAINING SCRIPT CREATED")
