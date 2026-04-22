"""
Self-Pruning Neural Network on CIFAR-10
========================================
This script implements a neural network that learns to prune itself
during training using learnable gate parameters and L1 sparsity regularization.

Structure:
  1. PrunableLinear  - custom linear layer with sigmoid-gated weights
  2. PrunableNet     - full network built from PrunableLinear layers
  3. Training loop   - total loss = cross-entropy + λ * L1(gates)
  4. Evaluation      - accuracy + sparsity level for multiple λ values
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# PART 1: Custom PrunableLinear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that attaches a learnable scalar gate
    to every weight.  During the forward pass the gate is squashed through a
    sigmoid so it lives in (0, 1).  Multiplying the weight by its gate allows
    the optimiser to push gates toward 0, effectively removing that weight.

    Parameters
    ----------
    in_features  : int  – number of input features
    out_features : int  – number of output neurons
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()

        # Standard weight and bias – same as nn.Linear
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores: one learnable scalar per weight element.
        # Initialised to a small positive value so sigmoid(score) ≈ 0.6,
        # meaning all gates start open and the sparsity loss must earn its keep.
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # Initialise weights with Kaiming uniform (same as nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        # Initialise gate scores so sigmoid ≈ 0.5  (scores near 0)
        nn.init.zeros_(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: convert raw scores → gates in (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)          # shape: (out, in)

        # Step 2: element-wise multiply weights by their gates
        pruned_weights = self.weight * gates             # shape: (out, in)

        # Step 3: standard affine transform  y = xWᵀ + b
        # Gradients flow through both self.weight and self.gate_scores
        return nn.functional.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached from computation graph)."""
        return torch.sigmoid(self.gate_scores).detach()


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: Network Definition
# ─────────────────────────────────────────────────────────────────────────────

class PrunableNet(nn.Module):
    """
    A feed-forward network for CIFAR-10 image classification.
    All linear layers are PrunableLinear so every weight has a learned gate.

    Architecture
    ────────────
    Input  : 32 × 32 × 3  =  3072 pixels (flattened)
    Hidden : 512 → ReLU → Dropout(0.3)
    Hidden : 256 → ReLU → Dropout(0.3)
    Hidden : 128 → ReLU
    Output : 10 logits  (one per CIFAR-10 class)
    """

    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)          # flatten  (B, 3*32*32)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of ALL gate values across every PrunableLinear layer.
        Because sigmoid outputs are always positive, |gate| == gate, so this
        is simply the sum of all gate values.  Minimising this term pushes
        gates toward 0 (L1 is known to induce exact zeros).
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + torch.sigmoid(module.gate_scores).sum()
        return total

    def compute_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate below the threshold is considered 'pruned'.
        """
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().cpu().numpy().ravel())
        all_gates = np.concatenate(all_gates)
        pruned    = (all_gates < threshold).sum()
        return float(pruned) / len(all_gates) * 100.0      # percentage

    def collect_all_gates(self) -> np.ndarray:
        """Collect all gate values into a single flat numpy array."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().cpu().numpy().ravel())
        return np.concatenate(all_gates)


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: Data Loading
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """Download CIFAR-10 and return train / test DataLoaders."""

    # Standard normalisation values for CIFAR-10
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root='./data', train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=256,        shuffle=False,
                              num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# PART 4: Training & Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, lambda_sparse, device):
    """Run one full pass over the training set and return average total loss."""
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(images)

        # Classification loss
        cls_loss = criterion(logits, labels)

        # Sparsity regularisation  (L1 on sigmoid gates)
        sp_loss = model.sparsity_loss()

        # Combined loss
        loss = cls_loss + lambda_sparse * sp_loss

        # Backward pass – gradients flow to both weights and gate_scores
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    """Return accuracy (%) on the given DataLoader."""
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return correct / total * 100.0


def train_and_evaluate(lambda_sparse: float,
                       train_loader,
                       test_loader,
                       device,
                       num_epochs: int = 30,
                       lr: float = 1e-3):
    """
    Full training run for one value of λ.

    Returns
    -------
    model        : trained PrunableNet
    test_acc     : float – final test accuracy in %
    sparsity     : float – percentage of gates < 1e-2
    """
    print(f"\n{'='*55}")
    print(f"  Training with λ = {lambda_sparse:.0e}   ({num_epochs} epochs)")
    print(f"{'='*55}")

    model     = PrunableNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Reduce LR when validation loss plateaus
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, lambda_sparse, device
        )
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            acc      = evaluate(model, test_loader, device)
            sparsity = model.compute_sparsity()
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
                  f"Test Acc: {acc:.2f}% | Sparsity: {sparsity:.1f}%")

    # Final metrics after full training
    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.compute_sparsity()

    print(f"\n  ✔ Final  → Accuracy: {final_acc:.2f}%  |  "
          f"Sparsity: {final_sparsity:.1f}%")

    return model, final_acc, final_sparsity


# ─────────────────────────────────────────────────────────────────────────────
# PART 5: Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(model, lambda_val: float, save_path: str = None):
    """
    Plot histogram of all gate values for the given trained model.
    A successful pruning run shows a large spike at 0 and a separate
    cluster of remaining active gates clustered above 0.
    """
    gates = model.collect_all_gates()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gates, bins=100, color='steelblue', edgecolor='white', linewidth=0.3)
    ax.axvline(x=0.01, color='red', linestyle='--', linewidth=1.5,
               label='Prune threshold (0.01)')
    ax.set_xlabel('Gate Value  σ(gate_score)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'Gate Value Distribution  (λ = {lambda_val:.0e})', fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Plot saved → {save_path}")
    else:
        plt.show()

    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Device setup ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, test_loader = get_cifar10_loaders(batch_size=128)

    # ── Lambda values to compare ──────────────────────────────────────────────
    # Low λ  → minimal pruning, best accuracy
    # Mid λ  → balanced trade-off
    # High λ → aggressive pruning, lower accuracy
    lambda_values = [1e-5, 1e-4, 1e-3]

    results      = {}          # lambda → (accuracy, sparsity)
    best_model   = None
    best_lambda  = None
    best_acc     = -1.0

    for lam in lambda_values:
        model, acc, sparsity = train_and_evaluate(
            lambda_sparse=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            num_epochs=30,
            lr=1e-3,
        )
        results[lam] = (acc, sparsity)

        # Track the model with highest test accuracy for plotting
        if acc > best_acc:
            best_acc    = acc
            best_model  = model
            best_lambda = lam

    # ── Results table ─────────────────────────────────────────────────────────
    print("\n\n" + "═" * 50)
    print("  RESULTS SUMMARY")
    print("═" * 50)
    print(f"  {'Lambda':<12} {'Test Accuracy':>15} {'Sparsity (%)':>14}")
    print("  " + "-" * 44)
    for lam, (acc, sp) in results.items():
        print(f"  {lam:<12.0e} {acc:>14.2f}% {sp:>13.1f}%")
    print("═" * 50)

    # ── Gate distribution plot for best model ─────────────────────────────────
    plot_gate_distribution(
        best_model,
        lambda_val=best_lambda,
        save_path="gate_distribution.png",
    )

    print("\nDone! See gate_distribution.png for the gate value histogram.")


if __name__ == "__main__":
    main()
