from pathlib import Path
import re

src = Path("exp3_noniid_ucf101_v3.py")
dst = Path("exp3_noniid_ucf101_v4.py")

code = src.read_text(encoding="utf-8-sig")

code = (
    "from selector_v2 import select_groups_v2, minimum_budget_bytes\n"
    + code
)

start = code.index("            gamma = min(")
end = code.index('            rec["quality_norm"]', start)

new = """            minimum = minimum_budget_bytes(costs)
            floor = minimum / full_param_bytes

            if not 0 <= args.gamma_min <= args.gamma_max <= 1:
                raise ValueError("Invalid gamma range")

            if args.gamma_max < floor:
                raise ValueError("Maximum budget is infeasible")

            if args.fixed_gamma is not None:
                gamma = args.fixed_gamma

                if not floor <= gamma <= 1.0:
                    raise ValueError("Fixed budget is infeasible")
            else:
                gamma = min(
                    args.gamma_max,
                    max(args.gamma_min, floor, gamma_raw),
                )

            budget = int(gamma * full_param_bytes)

            scores = (
                rec["magnitudes"]
                if args.selection == "magnitude"
                else rec["utilities"]
            )

            selected, selected_bytes = select_groups_v2(
                scores,
                costs,
                budget,
                mode=args.selection,
                seed=args.seed + 1009 * r + i,
            )

            assert selected_bytes <= budget

            rec["budget_bytes"] = budget
            rec["budget_utilization"] = selected_bytes / budget

"""

code = code[:start] + new + code[end:]

pattern = r'("--gamma-min",\s*type=float,\s*default=)0\.25'
code, count = re.subn(pattern, r'\g<1>0.35', code)
assert count == 1

marker = "    args = parser.parse_args()"
assert code.count(marker) == 1

code = code.replace(
    marker,
    """    parser.add_argument(
        "--selection",
        choices=["stu", "magnitude", "random"],
        default="stu",
    )

    parser.add_argument(
        "--fixed-gamma",
        type=float,
        default=None,
    )

""" + marker
)

code = code.replace(
    "runs/exp3_v3_",
    "runs/exp3_v4_"
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("COST-AWARE SELECTOR INTEGRATED")
print("STRICT BUDGET ENFORCEMENT ENABLED")
print("FIXED BUDGET MODE ADDED")
print("V4 TRAINING SCRIPT CREATED")
