from pathlib import Path

src = Path("exp3_noniid_ucf101_v9.py")
dst = Path("exp3_noniid_ucf101_v10.py")

if dst.exists():
    raise FileExistsError(dst)

text = src.read_text(encoding="utf-8-sig")

def replace_once(old, new):
    global text
    assert text.count(old) == 1, f"Unexpected match: {old}"
    text = text.replace(old, new, 1)

replace_once(
    "from selector_v3 import select_groups_exact",
    "from selector_v3 import select_groups_exact\n"
    "from selector_v4 import select_groups_rotating"
)

replace_once(
    '            if args.selector == "exact" and args.selection != "random":',
    '''            if args.selector == "rotating" and args.selection != "random":
                selected, selected_bytes = select_groups_rotating(
                    scores, costs, budget, r
                )
            elif args.selector == "exact" and args.selection != "random":'''
)

replace_once(
    'choices=["greedy", "exact"],',
    'choices=["greedy", "exact", "rotating"],'
)

dst.write_text(text, encoding="utf-8")

print("V10 PATCH SUCCESSFUL")
print("Original V8 and V9 preserved")
