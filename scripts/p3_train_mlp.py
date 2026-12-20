
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
# [변경 12/13] True: p2의 train+val 영상을 모두 학습에 쓰고 마지막(30번째) epoch 모델을 저장
#   (val 24개로 best epoch를 고르면 val 정확도가 0.65~0.90으로 흔들려 운에 좌우됨)
#   False: 교수님 원래 방식 (80% 학습, val 정확도 최고 epoch 저장)
TRAIN_ON_ALL = True

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    if TRAIN_ON_ALL:   # [변경] val 영상도 학습에 포함
        X_train = np.concatenate([X_train, X_val])
        y_train = np.concatenate([y_train, y_val])
        print("TRAIN_ON_ALL: train+val 전부 학습, 마지막 epoch 저장 (아래 Val Acc는 학습에 포함된 데이터라 참고용)")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # [변경] 입력 크기를 데이터에서 계산 (창 길이 x 99). 창 60이면 60*99=5940
    model = ActionMLP(input_size=X_train.shape[1] * X_train.shape[2], num_classes=4).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if not TRAIN_ON_ALL and val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    if TRAIN_ON_ALL:   # [변경] 마지막 epoch 모델 저장
        torch.save(model.state_dict(), MODEL_DIR / "best_mlp.pth")
        print("Saved last-epoch model -> checkpoints/best_mlp.pth")

    print("\nTraining completed.")
    if not TRAIN_ON_ALL:
        print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
