from pathlib import Path

src = Path("exp3_noniid_ucf101_v8.py")
dst = Path("exp3_noniid_ucf101_v9.py")

if dst.exists():
    raise FileExistsError(dst)

text = src.read_text(encoding="utf-8-sig")

def replace_once(old, new):
    global text
    assert text.count(old) == 1, f"Unexpected match: {old}"
    text = text.replace(old, new, 1)

replace_once(
    "from selector_v2 import select_groups_v2, minimum_budget_bytes",
    "from selector_v2 import select_groups_v2, minimum_budget_bytes\n"
    "from selector_v3 import select_groups_exact"
)

old = """            selected, selected_bytes = select_groups_v2(
                scores,
                costs,
                budget,
                mode=args.selection,
                seed=args.seed + 1009 * r + i,
            )"""

new = """            selection_start = time.perf_counter()

            if args.selector == "exact" and args.selection != "random":
                selected, selected_bytes = select_groups_exact(
                    scores, costs, budget
                )
            else:
                selected, selected_bytes = select_groups_v2(
                    scores,
                    costs,
                    budget,
                    mode=args.selection,
                    seed=args.seed + 1009 * r + i,
                )

            rec["selection_ms"] = (
                time.perf_counter() - selection_start
            ) * 1000.0"""

replace_once(old, new)

replace_once(
    '            "budget_utilization",',
    '            "budget_utilization",\n'
    '            "selection_ms",'
)

replace_once(
    '                    rec["budget_utilization"],',
    '                    rec["budget_utilization"],\n'
    '                    rec["selection_ms"],'
)

replace_once(
    '    parser.add_argument(\n        "--fixed-gamma",',
    '''    parser.add_argument(
        "--selector",
        choices=["greedy", "exact"],
        default="greedy",
    )

    parser.add_argument(
        "--fixed-gamma",'''
)

dst.write_text(text, encoding="utf-8")

print("V9 PATCH SUCCESSFUL")
print("Original V8 preserved")
