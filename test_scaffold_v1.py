import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scaffold_v1 import init_controls, train_client_scaffold

torch.manual_seed(42)

model = nn.Linear(4, 3)
device = torch.device("cpu")

x = torch.randn(32, 4)
y = torch.randint(0, 3, (32,))

loader = DataLoader(
    TensorDataset(x, y),
    batch_size=8,
    shuffle=False
)

c = init_controls(model)
ci = init_controls(model)

before = {
    n: p.detach().clone()
    for n, p in model.named_parameters()
}

loss, ci_new, steps = train_client_scaffold(
    model, loader,
    nn.CrossEntropyLoss(),
    device, 1, 0.01, c, ci
)

assert steps == 4

for n, p in model.named_parameters():
    expected = (
        before[n] - p.detach()
    ) / (steps * 0.01)

    assert torch.allclose(
        ci_new[n], expected,
        atol=1e-6
    )

print("Loss:", loss)
print("Successful steps:", steps)
print("Control norm:", sum(
    v.norm().item() for v in ci_new.values()
))
print("SCAFFOLD OPTION-II SANITY PASSED")
