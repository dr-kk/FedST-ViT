from pathlib import Path

src = Path("exp3_noniid_ucf101_v12.py")
dst = Path("exp3_noniid_video_v13.py")

assert not dst.exists(), dst

s = src.read_text(encoding="utf-8-sig")

def replace(old, new, count=1):
    global s
    assert s.count(old) == count, (
        old, s.count(old), count
    )
    s = s.replace(old, new)

replace(
    "        model.head.in_features,\n        101,",
    "        model.head.in_features,\n        args.num_classes,",
    2
)

replace(
    "def normalized_label_entropy(dataset, indices, num_classes=101):",
    """def normalized_label_entropy(dataset, indices, num_classes=None):
    if num_classes is None:
        num_classes = len(set(get_labels(dataset)))"""
)

replace(
    "                num_classes=101,",
    "                num_classes=args.num_classes,"
)

replace(
    "    num_classes=101,\n):",
    """    num_classes=None,
):
    if num_classes is None:
        num_classes = len(set(get_labels(dataset)))"""
)

replace(
    '    args = parser.parse_args()',
    '''    parser.add_argument(
        "--dataset",
        choices=["ucf101", "hmdb51"],
        default="ucf101"
    )

    args = parser.parse_args()

    args.num_classes = (
        101 if args.dataset == "ucf101" else 51
    )'''
)

replace(
    '''    if split_dir.resolve().name != "ucf101_v2":
        raise ValueError("Corrected ucf101_v2 split required")''',
    '''    expected_split = {
        "ucf101": "ucf101_v2",
        "hmdb51": "hmdb51_v1",
    }[args.dataset]

    if split_dir.resolve().name != expected_split:
        raise ValueError(
            f"Corrected {expected_split} split required"
        )'''
)

replace(
    'print("Exp-3: Non-IID UCF101")',
    'print(f"Exp-3: Non-IID {args.dataset.upper()}")'
)

replace(
    '"Exp-3: Non-IID UCF101 comparison "',
    '"Exp-3: Non-IID UCF101/HMDB51 comparison "'
)

dst.write_text(s, encoding="utf-8")

print("V13 DUAL-DATASET INTEGRATION PASSED")
print("V12 AND PREVIOUS RESULTS PRESERVED")
