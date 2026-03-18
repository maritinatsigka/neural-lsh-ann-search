import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class MLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        # first layer: input -> hidden
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        # optional extra hidden layers
        for _ in range(max(0, num_layers - 2)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        # last layer: hidden -> output logits (one per class/bin)
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # handle single vector (no batch dimension)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        return self.net(x)


def build_mlp(input_dim: int, num_classes: int, hidden_dim: int, num_layers: int, seed: int = 1) -> MLP:
    # fix random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    return MLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )


def train_model(model: MLP, data: np.ndarray, labels: np.ndarray, args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)

    X = torch.from_numpy(data).float()
    y = torch.from_numpy(labels).long()
    dataset = TensorDataset(X, y)

    # training hyperparameters from args (with defaults)
    bs = getattr(args, "batch_size", 128)
    loader = DataLoader(dataset, batch_size=bs, shuffle=True)

    lr = getattr(args, "lr", 1e-3)
    epochs = getattr(args, "epochs", 10)

    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
            nb += 1
        print(f"[train] epoch {epoch+1}/{epochs}, loss={total_loss / max(1, nb):.4f}")

    # return trained model on CPU in eval mode
    model.to("cpu")
    model.eval()
    return model
