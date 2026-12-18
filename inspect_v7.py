from pathlib import Path

src = Path("exp3_noniid_ucf101_v7.py")
dst = Path("exp3_noniid_ucf101_v8.py")

code = src.read_text(encoding="utf-8-sig")

start = code.index("    if args.smoke:")
end = code.index("    args.rounds = 1", start) if "    args.rounds = 1" in code[start:] else -1

if end == -1:
    raise RuntimeError("Smoke block requires inspection")

print("SMOKE BLOCK:")
print(code[start:end+100])

print("INSPECTION PASSED")
