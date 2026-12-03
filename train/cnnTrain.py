# import libraries
import os
import copy

import numpy as np
import torch
from torch import optim, nn
from torchvision import transforms

# hyperparameters

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
IMG_SIZE = (28, 28)
LEARNING_RATE = 1e-3
EPOCHS = 60
MODEL_PATH = "train/cnn.pth"

# Test Accuracy: 92.52%

# ------------------------------------------------------------------
# data
# ------------------------------------------------------------------

def build_dataloaders():
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    train_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        normalize,
    ])

    test_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        normalize,
    ])

    class NpzDataset(torch.utils.data.Dataset):
        def __init__(self, images, labels, transform):
            self.images = images
            self.labels = labels
            self.transform = transform
            self.to_pil = transforms.ToPILImage()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            image = self.to_pil(self.images[index])
            return self.transform(image), int(self.labels[index])

    data_path = os.path.join(os.path.dirname(__file__), "data.npz")
    with np.load(data_path) as data:
        images = data["X"]
        labels = data["y"]
        classes = data["classes"]

    train_indices = []
    test_indices = []
    generator = torch.Generator().manual_seed(42)
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        permutation = torch.randperm(len(class_indices), generator=generator).numpy()
        class_indices = class_indices[permutation]
        split_index = len(class_indices) // 2
        train_indices.extend(class_indices[:split_index])
        test_indices.extend(class_indices[split_index:])

    train_dataset = NpzDataset(images, labels, train_transform)
    test_dataset = NpzDataset(images, labels, test_transform)
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    test_subset = torch.utils.data.Subset(test_dataset, test_indices)

    train_loader = torch.utils.data.DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader, len(classes)


# ------------------------------------------------------------------
# model building blocks
# ------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ConvStage(nn.Module):
    """4 ConvBlock arka arkaya. Ilk blok kanal sayisini degistirir, digerleri sabit tutar."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block1 = ConvBlock(in_channels, out_channels)
        self.block2 = ConvBlock(out_channels, out_channels)
        self.block3 = ConvBlock(out_channels, out_channels)
        self.block4 = ConvBlock(out_channels, out_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool1(x)
        return x


class Classifier(nn.Module):
    """Flatten -> FC -> Dropout -> FC"""

    def __init__(self, in_features, hidden_features, num_classes):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dropout = nn.Dropout(0.25)
        self.fc2 = nn.Linear(hidden_features, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.dropout(self.fc1(x))
        x = self.fc2(x)
        return x


# ------------------------------------------------------------------
# full model
# ------------------------------------------------------------------

class CNNModel(nn.Module):
    def __init__(self, num_classes=20):
        super().__init__()

        self.stem = ConvBlock(3, 32)

        self.stage2 = ConvStage(32, 64)

        self.stage3 = ConvStage(64, 96)

        self.stage4 = ConvStage(96, 128)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = Classifier(128 * 2 * 2, 128, num_classes)

    def forward(self, x):
        x = self.stem(x)

        x = self.stage2(x)

        x = self.stage3(x)

        x = self.stage4(x)

        x = self.adaptive_pool(x)

        return self.classifier(x)


# ------------------------------------------------------------------
# callbacks
# ------------------------------------------------------------------

class EarlyStopping:

    def __init__(self, patience):
        self.patience = patience
        self.best_loss = np.inf
        self.best_model = None
        self.counter = 0

    def __call__(self, loss, model):
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_model = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience


# ------------------------------------------------------------------
# train / evaluate
# ------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()

    return correct / len(loader.dataset) * 100


def fit(model, train_loader):
    early_stopping = EarlyStopping(patience=6)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.2, patience=3)

    for epoch in range(EPOCHS):
        avg_train_loss = train_one_epoch(model, train_loader, criterion, optimizer)

        if early_stopping(avg_train_loss, model):
            print(f"Early stopping at epoch {epoch + 1}")
            break

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_train_loss:.5f}")
        scheduler.step(avg_train_loss)

    return early_stopping.best_model


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main():
    train_loader, test_loader, num_classes = build_dataloaders()

    model = CNNModel(num_classes=num_classes).to(device)
    best_state = fit(model, train_loader)

    model_dir = os.path.dirname(MODEL_PATH)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    torch.save(best_state, MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH))
    accuracy = evaluate(model, test_loader)
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()