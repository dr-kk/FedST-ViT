from pathlib import Path

src = Path("exp3_noniid_video_v15.py")
dst = Path("exp3_noniid_video_v16.py")

assert not dst.exists()

s = src.read_text(encoding="utf-8-sig")

old = 'choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova"]'

assert s.count(old) == 1

s = s.replace(
    old,
    'choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova", "heterofl"]'
)

old = '    if args.method in {"fedavg", "fedprox", "scaffold", "fednova"}:'

assert s.count(old) == 1

s = s.replace(
    old,
    '''    if args.method == "heterofl":
        from heterofl_runner_v1 import run_heterofl

        summary = run_heterofl(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
            base,
        )

    elif args.method in {"fedavg", "fedprox", "scaffold", "fednova"}:'''
)

compile(s, str(dst), "exec")

dst.write_text(s, encoding="utf-8")

print("V16 HETEROFL INTEGRATION PASSED")
print("V15 PRESERVED")
