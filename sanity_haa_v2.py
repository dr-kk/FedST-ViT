from haa_v2 import aggregation_weights

records = [
    {"samples": 100, "quality_norm": 0.0, "diversity": 0.0},
    {"samples": 100, "quality_norm": 0.5, "diversity": 0.5},
    {"samples": 100, "quality_norm": 1.0, "diversity": 1.0},
]

for mode in ["sample", "haa"]:
    weights = aggregation_weights(records, mode)

    print("Mode:", mode)
    print("Weights:", [round(w, 6) for w in weights])
    print("Sum:", sum(weights))

    assert all(w > 0 for w in weights)

print("HAA V2 SANITY CHECK PASSED")
