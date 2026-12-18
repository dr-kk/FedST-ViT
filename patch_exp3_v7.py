from pathlib import Path

src = Path("exp3_noniid_ucf101_v6.py")
dst = Path("exp3_noniid_ucf101_v7.py")

code = src.read_text(encoding="utf-8-sig")


def replace_checked(old, new, expected=1):
    global code
    count = code.count(old)
    if count != expected:
        raise RuntimeError(
            f"Expected {expected}, found {count}: {old[:80]}"
        )
    code = code.replace(old, new)


# Common metrics for both methods
replace_checked(
    '            "cumulative_uplink_mb",',
    '''            "cumulative_uplink_mb",
            "downlink_mib_round",
            "total_mib_round",
            "cumulative_downlink_mib",
            "cumulative_total_mib",
            "total_reduction_pct",''',
    2
)

# FedAvg accounting
replace_checked(
    "        cumulative += uplink_ref",
    """        cumulative += uplink_ref

        downlink_mib = uplink_ref
        total_mib = uplink_ref + downlink_mib
        cumulative_downlink = r * downlink_mib
        cumulative_total = cumulative + cumulative_downlink
        total_reduction = 0.0"""
)

# FedST accounting
replace_checked(
    "        cumulative += uplink_mb",
    """        cumulative += uplink_mb

        downlink_mib = fedavg_uplink
        total_mib = uplink_mb + downlink_mib
        cumulative_downlink = r * downlink_mib
        cumulative_total = cumulative + cumulative_downlink

        total_reduction = 100.0 * (
            1.0 - total_mib / (2.0 * fedavg_uplink)
        )"""
)

# Append metrics to both CSV rows
replace_checked(
    """                cumulative,
                round_sec,""",
    """                cumulative,
                downlink_mib,
                total_mib,
                cumulative_downlink,
                cumulative_total,
                total_reduction,
                round_sec,""",
    2
)

# Client-level resource and budget logging
replace_checked(
    '            "selected_mb",',
    '''            "selected_mb",
            "bandwidth_score",
            "budget_bytes",
            "selected_bytes",
            "budget_utilization",'''
)

replace_checked(
    """                    / (1024 ** 2),
                    omegas[i],""",
    """                    / (1024 ** 2),
                    rec["bandwidth"],
                    rec["budget_bytes"],
                    rec["selected_bytes"],
                    rec["budget_utilization"],
                    omegas[i],"""
)

# Summary metrics
replace_checked(
    '''        "cumulative_uplink_mb":
            cumulative,''',
    '''        "cumulative_uplink_mb":
            cumulative,
        "cumulative_downlink_mib":
            cumulative_downlink,
        "cumulative_total_mib":
            cumulative_total,
        "total_reduction_pct":
            total_reduction,''',
    2
)

# Display total communication
replace_checked(
    '        print("Round Results")',
    '''        print("Round Results")
        print(f"Downlink: {downlink_mib:.2f} MiB")
        print(f"Total payload: {total_mib:.2f} MiB")
        print(f"Cumulative total: {cumulative_total:.2f} MiB")
        print(f"Total reduction: {total_reduction:.2f}%")''',
    2
)

code = code.replace(
    "runs/exp3_v6_",
    "runs/exp3_v7_"
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("BIDIRECTIONAL ACCOUNTING INTEGRATED")
print("FEDAVG AND FEDST METRICS UPDATED")
print("CLIENT BUDGET LOGGING ENABLED")
print("V7 TRAINING SCRIPT CREATED")
