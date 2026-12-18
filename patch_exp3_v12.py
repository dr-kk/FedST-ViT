from pathlib import Path

src = Path("exp3_noniid_ucf101_v11.py")
dst = Path("exp3_noniid_ucf101_v12.py")

if dst.exists():
    raise FileExistsError(dst)

text = src.read_text(encoding="utf-8-sig")

a = text.index("def run_fedavg(")
b = text.index("def run_fedst(", a)

part = text[a:b]

old = """            loss = base.train_client(
                model,
                loader,
                criterion,
                device,
                args.local_epochs,
                args.lr,
                args.weight_decay,
            )"""

new = """            if args.method == "fedprox":
                loss = train_client_fedprox(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    args.weight_decay,
                    mu=args.mu,
                )
            else:
                loss = base.train_client(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    args.weight_decay,
                )"""

assert part.count(old) == 1
part = part.replace(old, new, 1)

part = part.replace(
    'f"FedAvg Non-IID Round "',
    'f"{method_name} Non-IID Round "'
)

part = part.replace(
    '"method":\n            "FedAvg",',
    '"method":\n            method_name,'
)

part = part.replace(
    '    weights = Swin3D_T_Weights.DEFAULT',
    '''    method_name = (
        "FedProx" if args.method == "fedprox"
        else "FedAvg"
    )

    weights = Swin3D_T_Weights.DEFAULT''',
    1
)

text = text[:a] + part + text[b:]

text = (
    "from fedprox_v1 import train_client_fedprox\n"
    + text
)

old = '''            "fedavg",
            "fedst",'''

new = '''            "fedavg",
            "fedprox",
            "fedst",'''

assert text.count(old) == 1
text = text.replace(old, new, 1)

old = '    args = parser.parse_args()'

new = '''    parser.add_argument(
        "--mu", type=float, default=0.01
    )

    args = parser.parse_args()'''

assert text.count(old) == 1
text = text.replace(old, new, 1)

old = '    if args.method == "fedavg":'

new = '    if args.method in {"fedavg", "fedprox"}:'

assert text.count(old) == 1
text = text.replace(old, new, 1)

dst.write_text(text, encoding="utf-8")

print("V12 FEDPROX INTEGRATION SUCCESSFUL")
print("V11 AND ORIGINAL RESULTS PRESERVED")
