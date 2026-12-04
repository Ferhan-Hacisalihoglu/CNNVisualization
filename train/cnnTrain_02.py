
# import libraries
import os
import copy

import numpy as np
import torch
from torch import optim, nn
from torchvision import transforms

# hyperparameters

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
EPOCHS = 100

EMBEDDING_SIZE = 32
CONTRASTIVE_MARGIN = 1.0
DISTANCE_THRESHOLD = 0.5

MODEL_PATH = "train/cnn_02.pth"

# Test Accuracy: 87.06%

# ------------------------------------------------------------------
# data
# ------------------------------------------------------------------

def create_pairs(indices, labels, seed=42):

    rng = np.random.default_rng(seed)

    class_indices = {
        label: indices[labels[indices] == label]
        for label in np.unique(labels[indices])
    }

    pairs = []

    for index in indices:

        label = labels[index]

        positive_candidates = class_indices[label]
        positive_candidates = positive_candidates[positive_candidates != index]

        negative_candidates = indices[labels[indices] != label]

        if len(positive_candidates) == 0:
            raise ValueError(
                f"Class {label} needs at least 2 images in each split."
            )

        if len(negative_candidates) == 0:
            raise ValueError("At least 2 different classes are required.")

        positive_index = rng.choice(positive_candidates)
        negative_index = rng.choice(negative_candidates)

        # Same class = 1
        pairs.append((index, positive_index, 1.0))

        # Different class = 0
        pairs.append((index, negative_index, 0.0))

    rng.shuffle(pairs)

    return np.asarray(pairs, dtype=np.float64)


def build_dataloaders():

    normalize = transforms.Normalize(mean=[0.5], std=[0.5])

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine( degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), fill=0),
        transforms.ToTensor(),
        normalize,
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    class NpzPairDataset(torch.utils.data.Dataset):

        def __init__(self, images, pairs, transform):

            self.images = images
            self.pairs = pairs
            self.transform = transform
            self.to_pil = transforms.ToPILImage()

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, index):

            image1_index, image2_index, same = self.pairs[index]

            image1 = self.to_pil(self.images[int(image1_index)])
            image2 = self.to_pil(self.images[int(image2_index)])

            image1 = self.transform(image1)
            image2 = self.transform(image2)

            return (
                image1,
                image2,
                torch.tensor(same, dtype=torch.float32)
            )

    data_path = os.path.join(os.path.dirname(__file__), "data.npz")

    with np.load(data_path) as data:

        images = data["X"]
        labels = data["y"]

    # Stratified 50/50 train-test split

    train_indices = []
    test_indices = []

    generator = torch.Generator().manual_seed(42)

    for label in np.unique(labels):

        class_indices = np.flatnonzero(labels == label)

        permutation = torch.randperm(
            len(class_indices),
            generator=generator
        ).numpy()

        class_indices = class_indices[permutation]

        split_index = len(class_indices) // 2

        train_indices.extend(class_indices[:split_index])
        test_indices.extend(class_indices[split_index:])

    train_indices = np.asarray(train_indices)
    test_indices = np.asarray(test_indices)

    # Create pairs independently for each split

    train_pairs = create_pairs(train_indices, labels, seed=42)
    test_pairs = create_pairs(test_indices, labels, seed=123)

    train_dataset = NpzPairDataset( images, train_pairs, train_transform)
    test_dataset = NpzPairDataset(images,test_pairs,test_transform)
    train_loader = torch.utils.data.DataLoader( train_dataset, batch_size=BATCH_SIZE, shuffle=True )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader


# ------------------------------------------------------------------
# model building blocks
# ------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU"""

    def __init__(self, in_channels, out_channels):

        super().__init__()
        self.conv = nn.Conv2d( in_channels, out_channels, kernel_size=3, stride=1, padding=1 )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x


class ConvStage(nn.Module):
    """2 ConvBlock -> MaxPool"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block1 = ConvBlock(in_channels, out_channels)
        self.block2 = ConvBlock(out_channels, out_channels)
        self.pool1 = nn.MaxPool2d( kernel_size=2, stride=2 )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool1(x)

        return x


# ------------------------------------------------------------------
# embedding head
# ------------------------------------------------------------------

class EmbeddingHead(nn.Module):
    """Flatten -> FC -> ReLU -> FC -> L2 Normalize"""

    def __init__(self, in_features, hidden_features, embedding_size):

        super().__init__()

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(  in_features, hidden_features )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear( hidden_features, embedding_size )

    def forward(self, x):
        x = self.flatten(x)

        x = self.relu(self.fc1(x))

        x = self.dropout(x)

        x = self.fc2(x)

        x = nn.functional.normalize(x, p=2, dim=1)

        return x


# ------------------------------------------------------------------
# shared CNN encoder
# ------------------------------------------------------------------

class CNNEncoder(nn.Module):

    def __init__(self, embedding_size=32):

        super().__init__()

        self.stem = ConvBlock(1, 32)

        self.stage2 = ConvStage(32, 64)

        self.stage3 = ConvStage(64, 128)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        self.embedding_head = EmbeddingHead( 128 * 7 * 7, 128,  embedding_size )

    def forward(self, x):

        x = self.stem(x)

        x = self.stage2(x)

        x = self.stage3(x)

        x = self.adaptive_pool(x)

        x = self.embedding_head(x)

        return x


# ------------------------------------------------------------------
# full Siamese model
# ------------------------------------------------------------------

class SiameseNetwork(nn.Module):

    def __init__(self, embedding_size=32):

        super().__init__()

        # Both inputs use the SAME encoder and weights
        self.encoder = CNNEncoder(embedding_size)

    def forward(self, image1, image2):

        embedding1 = self.encoder(image1)

        embedding2 = self.encoder(image2)

        return embedding1, embedding2


# ------------------------------------------------------------------
# loss function
# ------------------------------------------------------------------

class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):

        super().__init__()

        self.margin = margin

    def forward(self, embedding1, embedding2, labels):

        distance = nn.functional.pairwise_distance( embedding1,embedding2)

        # Same class: minimize distance
        positive_loss = labels * distance.pow(2)

        # Different class: push distance beyond margin
        negative_loss = (1 - labels) * torch.clamp(self.margin - distance, min=0.0 ).pow(2)

        loss = positive_loss + negative_loss

        return loss.mean()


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

            self.best_model = copy.deepcopy(  model.state_dict() )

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

    for image1, image2, labels in loader:

        image1 = image1.to(device)
        image2 = image2.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        embedding1, embedding2 = model(image1, image2)

        loss = criterion( embedding1,  embedding2,  labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for image1, image2, labels in loader:

            image1 = image1.to(device)
            image2 = image2.to(device)
            labels = labels.to(device)

            embedding1, embedding2 = model(image1, image2)

            distances = nn.functional.pairwise_distance(
                embedding1,
                embedding2
            )

            # Distance below threshold = same class
            predictions = (
                distances < DISTANCE_THRESHOLD
            ).float()

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return correct / total * 100


def fit(model, train_loader):

    early_stopping = EarlyStopping(patience=6)

    criterion = ContrastiveLoss(margin=CONTRASTIVE_MARGIN)

    optimizer = optim.SGD(model.parameters(),lr=LEARNING_RATE,momentum=0.9)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min", factor=0.2, patience=3)

    for epoch in range(EPOCHS):

        avg_train_loss = train_one_epoch( model, train_loader, criterion, optimizer)

        if early_stopping(avg_train_loss, model):
            print(f"Early stopping at epoch {epoch + 1}")
            break

        print( f"Epoch [{epoch + 1}/{EPOCHS}], " f"Loss: {avg_train_loss:.5f}")

        scheduler.step(avg_train_loss)

    return early_stopping.best_model


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main():

    train_loader, test_loader = build_dataloaders()

    model = SiameseNetwork(
        embedding_size=EMBEDDING_SIZE
    ).to(device)

    best_state = fit(model, train_loader)

    model_dir = os.path.dirname(MODEL_PATH)

    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    torch.save(best_state, MODEL_PATH)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    accuracy = evaluate(model, test_loader)

    print(f"Test Pair Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
