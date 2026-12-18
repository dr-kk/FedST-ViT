from acb_v2 import bandwidth_profiles, adaptive_budget

full = 111712000
minimum = 38487000

for mode in ["homogeneous", "heterogeneous"]:
    print("\nResource mode:", mode)

    profiles = bandwidth_profiles(5, mode, 42)

    for i, b in enumerate(profiles):
        gamma, budget = adaptive_budget(
            b, 0.5, 0.5,
            0.35, 0.45, 0.20,
            0.35, 0.65,
            minimum, full,
        )

        assert minimum <= budget <= int(0.65 * full)

        print(
            f"Client={i+1} "
            f"B={b:.2f} "
            f"Gamma={gamma:.4f} "
            f"Budget={budget/2**20:.3f} MiB"
        )

print("\nACB V2 SANITY CHECK PASSED")
