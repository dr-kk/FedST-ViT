from pathlib import Path

src = Path("exp3_noniid_ucf101_v2.py")
dst = Path("exp3_noniid_ucf101_v3.py")

code = src.read_text(encoding="utf-8-sig")

start = code.index("            stage_responses = (")
end = code.index("            H = normalized_label_entropy(", start)

new = """            block_responses = estimate_block_responses(
                model,
                calibration_batch,
                device,
                groups,
            )

            updates, utilities, magnitudes = compute_block_utilities(
                model,
                global_params,
                groups,
                block_responses,
                args.alpha,
            )

"""

code = code[:start] + new + code[end:]

code = (
    "from stu_v2 import estimate_block_responses, compute_block_utilities\n"
    + code
)

code = code.replace(
    '"utilities":\n                    utilities,',
    '"utilities":\n                    utilities,\n'
    '                "magnitudes":\n                    magnitudes,'
)

assert '"magnitudes":' in code

code = code.replace(
    "runs/exp3_v2_",
    "runs/exp3_v3_"
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("STU V2 INTEGRATION PASSED")
print("V3 TRAINING SCRIPT CREATED")
print("PREVIOUS SCRIPTS PRESERVED")
