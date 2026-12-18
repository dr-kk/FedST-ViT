from pathlib import Path

src = Path("exp3_noniid_ucf101_v4.py")
dst = Path("exp3_noniid_ucf101_v5.py")

code = src.read_text(encoding="utf-8-sig")

code = (
    "from acb_v2 import bandwidth_profiles, adaptive_budget\n"
    + code
)

old = """        # Homogeneous bandwidth for this experiment.
        bandwidth = [1.0] * args.clients"""

new = """        bandwidth = bandwidth_profiles(
            args.clients,
            args.resource_mode,
            args.seed,
        )"""

assert code.count(old) == 1
code = code.replace(old, new)

start = code.index("            gamma_raw = (")
end = code.index("            scores = (", start)

new = """            minimum = minimum_budget_bytes(costs)
            floor = minimum / full_param_bytes

            if args.fixed_gamma is not None:
                gamma = args.fixed_gamma

                if not floor <= gamma <= 1.0:
                    raise ValueError("Fixed budget is infeasible")

                budget = max(
                    minimum,
                    int(gamma * full_param_bytes),
                )
            else:
                gamma, budget = adaptive_budget(
                    bandwidth[i],
                    q_norm[i],
                    rec["diversity"],
                    args.eta_b,
                    args.eta_q,
                    args.eta_h,
                    args.gamma_min,
                    args.gamma_max,
                    minimum,
                    full_param_bytes,
                )

            rec["bandwidth"] = bandwidth[i]

"""

code = code[:start] + new + code[end:]

marker = "    args = parser.parse_args()"
assert code.count(marker) == 1

code = code.replace(
    marker,
    """    parser.add_argument(
        "--resource-mode",
        choices=["homogeneous", "heterogeneous"],
        default="heterogeneous",
    )

""" + marker
)

code = code.replace(
    "runs/exp3_v4_",
    "runs/exp3_v5_"
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("ACB V2 INTEGRATED")
print("HETEROGENEOUS RESOURCE MODE ENABLED")
print("FIXED BUDGET MODE PRESERVED")
print("V5 TRAINING SCRIPT CREATED")
