import math
import torch
from torchvision.models.video import swin3d_t

from exp2b_fedstvit_stageprotected_ucf101 import build_group_map
from stu_v2 import estimate_block_responses

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = swin3d_t(weights=None).to(device)
groups = build_group_map(model)

print("Device:", device)
print("Total parameter groups:", len(groups))

videos = torch.randn(1, 3, 16, 112, 112)
labels = torch.zeros(1, dtype=torch.long)

responses = estimate_block_responses(
    model, (videos, labels), device, groups
)

for name, (spatial, temporal) in responses.items():
    assert math.isfinite(spatial)
    assert math.isfinite(temporal)

    print(
        f"{name:20s} "
        f"S={spatial:.6f} "
        f"T={temporal:.6f}"
    )

assert len(responses) == len(groups) - 2

print("BLOCK RESPONSE SANITY CHECK PASSED")
