from pathlib import Path

src = Path("exp3_noniid_ucf101_v5.py")
dst = Path("exp3_noniid_ucf101_v6.py")

code = src.read_text(encoding="utf-8-sig")

code = (
    "from haa_v2 import aggregation_weights\n"
    + code
)

start = code.index("        raw_agg = []")
end = code.index(
    "        restore_global_parameters(",
    start
)

new = """        omegas = aggregation_weights(
            client_records,
            mode=args.aggregation,
            lambda_q=args.lambda_q,
            lambda_h=args.lambda_h,
        )

"""

code = code[:start] + new + code[end:]

marker = "    args = parser.parse_args()"
assert code.count(marker) == 1

code = code.replace(
    marker,
    """    parser.add_argument(
        "--aggregation",
        choices=["sample", "haa"],
        default="haa",
    )

    parser.add_argument(
        "--lambda-q",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-h",
        type=float,
        default=0.5,
    )

""" + marker
)

code = code.replace(
    "runs/exp3_v5_",
    "runs/exp3_v6_"
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("HAA V2 INTEGRATED")
print("SAMPLE-WEIGHTED BASELINE ENABLED")
print("GROUP-WISE AGGREGATION PRESERVED")
print("V6 TRAINING SCRIPT CREATED")
