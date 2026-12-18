import json
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models.video import Swin3D_T_Weights

from dataset_ucf101_v2 import UCF101DatasetV2
from eftvit_v3 import EFTViTSwin3DMasked
from eftvit_runner_v1 import restore_local
import exp2b_fedstvit_stageprotected_ucf101 as base

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda")

p = Path("runs/E5C_UCF101_EFTVIT_B05_K5_S42_R5")

ckpt = torch.load(
    p / "latest.pt",
    map_location="cpu",
    weights_only=False
)

args = ckpt["args"]

dataset = UCF101DatasetV2(
    args["root"],
    args["splits"],
    mode="val",
    split=1,
    num_frames=args["num_frames"],
    transform=Swin3D_T_Weights.DEFAULT.transforms()
)

assert len(dataset) == 1074

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0
)


class DiagnosticModel(EFTViTSwin3DMasked):

    mask_ratio = 0.0

    def forward(self, x):

        z = self.extract_features(
            x, self.mask_ratio
        )

        return self.forward_global(z)


model = DiagnosticModel(
    num_classes=101,
    pretrained=False
).to(device)

model.load_state_dict(
    ckpt["model"], strict=True
)

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.1
)

results = []

with torch.inference_mode():

    for k, state in enumerate(
        ckpt["client_states"]
    ):

        restore_local(model, state)

        row = {"client": k+1}

        for ratio in [0.0, 0.75]:

            model.mask_ratio = ratio

            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)

            score = base.evaluate(
                model, loader,
                criterion, device
            )

            key = (
                "unmasked" if ratio == 0
                else "masked"
            )

            row[key] = score

            print(
                f"Client {k+1} | "
                f"{key} | "
                f"Top1={score['top1']:.2f}% | "
                f"Top5={score['top5']:.2f}%",
                flush=True
            )

        results.append(row)

summary = {}

for key in ["unmasked", "masked"]:

    summary[key] = {
        metric: sum(
            r[key][metric] for r in results
        ) / len(results)
        for metric in ["top1", "top5", "loss"]
    }

report = {
    "checkpoint_round": ckpt["round"],
    "validation_samples": len(dataset),
    "clients": results,
    "mean": summary
}

with open(
    p / "mask_diagnostic.json",
    "x", encoding="utf-8"
) as f:

    json.dump(report, f, indent=2)

print(json.dumps(summary, indent=2))
print("EFTVIT DIAGNOSTIC COMPLETED")
