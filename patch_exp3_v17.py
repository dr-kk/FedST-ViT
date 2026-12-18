from pathlib import Path

src = Path("exp3_noniid_video_v16.py")
dst = Path("exp3_noniid_video_v17.py")

assert not dst.exists(), "V17 already exists"

s = src.read_text(encoding="utf-8-sig")

old = 'choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova", "heterofl"]'

new = 'choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova", "heterofl", "fedvit"]'

assert s.count(old) == 1

s = s.replace(old, new)

old = '    if args.method == "heterofl":'

new = '''    if args.method == "fedvit":
        from fedvit_runner_v1 import run_fedvit

        summary = run_fedvit(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
            base,
        )

    elif args.method == "heterofl":'''

assert s.count(old) == 1

s = s.replace(old, new)

dst.write_text(s, encoding="utf-8")

print("V17 CREATED SUCCESSFULLY")
print("V16 PRESERVED")

