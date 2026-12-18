import copy
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from fedprox_v1 import train_client_fedprox
from exp2b_fedstvit_stageprotected_ucf101 import train_client

torch.manual_seed(42)

device = torch.device("cpu")

base = nn.Sequential(
    nn.Linear(16, 32),
    nn.ReLU(),
    nn.Linear(32, 4)
)

x = torch.randn(64, 16)
y = torch.randint(0, 4, (64,))

loader = DataLoader(
    TensorDataset(x, y),
    batch_size=8,
    shuffle=False
)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

models = {
    "FedAvg": copy.deepcopy(base),
    "FedProx_mu0": copy.deepcopy(base),
    "FedProx_mu001": copy.deepcopy(base),
    "FedProx_mu1": copy.deepcopy(base),
}

loss_avg = train_client(
    models["FedAvg"], loader, criterion,
    device, 3, 0.01, 0.05
)

for name, mu in [
    ("FedProx_mu0", 0.0),
    ("FedProx_mu001", 0.01),
    ("FedProx_mu1", 1.0),
]:
    loss = train_client_fedprox(
        models[name], loader, criterion,
        device, 3, 0.01, 0.05, mu
    )
    print(f"{name}: CE loss={loss:.6f}")

difference = max(
    (a-b).abs().max().item()
    for a, b in zip(
        models["FedAvg"].parameters(),
        models["FedProx_mu0"].parameters()
    )
)

print(f"FedAvg CE loss: {loss_avg:.6f}")
print(f"Mu=0 maximum difference: {difference:.10f}")

assert difference < 1e-7

def drift(model):
    return sum(
        (a.detach()-b.detach()).square().sum().item()
        for a, b in zip(
            model.parameters(), base.parameters()
        )
    ) ** 0.5

for name, model in models.items():
    print(f"{name}: Parameter drift={drift(model):.6f}")

assert drift(models["FedProx_mu1"]) < drift(models["FedAvg"])

print("ALL FEDPROX SANITY TESTS PASSED")
