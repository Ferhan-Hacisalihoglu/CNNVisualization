"""FastAPI inference API for the Quick, Draw CNN."""
from __future__ import annotations

import base64
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_WEIGHTS = ROOT / "train" / "cnn_01.pth"
SIAMESE_WEIGHTS = ROOT / "train" / "cnn_02.pth"
DATASET = ROOT / "train" / "data.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ConvStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block1 = ConvBlock(in_channels, out_channels)
        self.block2 = ConvBlock(out_channels, out_channels)
        self.pool1 = nn.MaxPool2d(2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.pool1(x)


class Classifier(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, num_classes: int):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)
        self.fc2 = nn.Linear(hidden_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.relu(self.fc1(self.flatten(x)))))


class CNNModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = ConvBlock(1, 32)
        self.stage2 = ConvStage(32, 64)
        self.stage3 = ConvStage(64, 128)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = Classifier(128 * 7 * 7, 128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(self.adaptive_pool(x))


class EmbeddingHead(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, embedding_size: int):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_features, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return F.normalize(self.fc2(x), p=2, dim=1)


class CNNEncoder(nn.Module):
    def __init__(self, embedding_size: int = 32):
        super().__init__()
        self.stem = ConvBlock(1, 32)
        self.stage2 = ConvStage(32, 64)
        self.stage3 = ConvStage(64, 128)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.embedding_head = EmbeddingHead(128 * 7 * 7, 128, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.embedding_head(self.adaptive_pool(x))

    def forward_with_activations(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        stem = self.stem(x)
        stage2 = self.stage2(stem)
        stage3 = self.stage3(stage2)
        pooled = self.adaptive_pool(stage3)
        flattened = self.embedding_head.flatten(pooled)
        dense = self.embedding_head.relu(self.embedding_head.fc1(flattened))
        projected = self.embedding_head.dropout(dense)
        embedding = F.normalize(self.embedding_head.fc2(projected), p=2, dim=1)
        return embedding, {"stem": stem, "stage2": stage2, "stage3": stage3, "dense": dense}


class SiameseNetwork(nn.Module):
    def __init__(self, embedding_size: int = 32):
        super().__init__()
        self.encoder = CNNEncoder(embedding_size)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(image1), self.encoder(image2)

    def forward_with_activations(
        self, image1: torch.Tensor, image2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        embedding1, activations1 = self.encoder.forward_with_activations(image1)
        embedding2, activations2 = self.encoder.forward_with_activations(image2)
        activations: dict[str, torch.Tensor] = {}
        for name in activations1:
            combined = torch.cat((activations1[name], activations2[name]), dim=0)
            if combined.ndim == 4:
                channels = combined.mean(dim=(0, 2, 3))
            else:
                channels = combined.mean(dim=0)
            channels = torch.topk(channels.clamp_min(0), k=min(8, channels.numel())).values
            activations[name] = channels / channels.max().clamp_min(1e-8)
        return embedding1, embedding2, activations


class PredictionRequest(BaseModel):
    image: str = Field(min_length=32, max_length=2_000_000)


class ComparisonRequest(BaseModel):
    image1: str = Field(min_length=32, max_length=2_000_000)
    image2: str = Field(min_length=32, max_length=2_000_000)


LAYERS = [
    ("stem", "Kenarlar & çizgiler", "28×28 · 32 filtre"),
    ("stage2", "Basit şekiller", "14×14 · 64 filtre"),
    ("stage3", "Şekil birleşimleri", "7×7 · 128 filtre"),
]
classifier_model: CNNModel | None = None
siamese_model: SiameseNetwork | None = None
class_names: list[str] = []


@asynccontextmanager
async def lifespan(_: FastAPI):
    global classifier_model, siamese_model, class_names
    for checkpoint in (CLASSIFIER_WEIGHTS, SIAMESE_WEIGHTS):
        if not checkpoint.exists():
            raise RuntimeError(f"Model ağırlıkları bulunamadı: {checkpoint}")
    if DATASET.exists():
        with np.load(DATASET, allow_pickle=False) as dataset:
            class_names = [str(value) for value in dataset["classes"].tolist()]
    else:
        class_names = ["apple", "banana", "bicycle", "book", "butterfly", "car", "cat", "chair", "circle", "clock", "cloud", "cup", "envelope", "eyeglasses", "fish", "house", "ladder", "star", "sun", "umbrella"]
    classifier_model = CNNModel(len(class_names))
    classifier_state = torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE, weights_only=True)
    classifier_model.load_state_dict(classifier_state)
    classifier_model.to(DEVICE).eval()

    siamese_model = SiameseNetwork(embedding_size=32)
    siamese_state = torch.load(SIAMESE_WEIGHTS, map_location=DEVICE, weights_only=True)
    siamese_model.load_state_dict(siamese_state)
    siamese_model.to(DEVICE).eval()
    yield
    classifier_model = None
    siamese_model = None


app = FastAPI(title="Neural Canvas API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, object]:
    ready = classifier_model is not None and siamese_model is not None
    return {"status": "ok" if ready else "loading", "device": str(DEVICE), "classes": len(class_names), "models": ["classifier", "siamese"]}


def preprocess(data_url: str) -> torch.Tensor:
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        image_bytes = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(image_bytes)) as image:
            grayscale = image.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
            array = np.asarray(grayscale, dtype=np.float32).copy() / 255.0
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Geçerli bir PNG çizimi gönder.") from exc
    # Quick, Draw samples have a dark background and light strokes; match the
    # training pipeline's grayscale conversion, tensor scaling, and normalization.
    # Match the grayscale training images while compensating for the dark-gray
    # display background and mint brush used by the canvas UI.
    array = np.clip((array - 0.07) / 0.79, 0.0, 1.0)
    tensor = torch.from_numpy(array).unsqueeze(0)
    return ((tensor - 0.5) / 0.5).unsqueeze(0).to(DEVICE)


def feature_payload(activation: torch.Tensor, key: str, label: str, shape: str) -> dict[str, object]:
    maps = F.interpolate(activation[:, :8], size=(8, 8), mode="bilinear", align_corners=False)[0]
    encoded = []
    for index, feature in enumerate(maps):
        minimum, maximum = feature.min(), feature.max()
        normalized = (feature - minimum) / (maximum - minimum + 1e-8)
        encoded.append({"name": f"F{index + 1:02d}", "values": normalized.cpu().tolist()})
    return {"name": key, "label": label, "shape": shape, "maps": encoded}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, object]:
    if classifier_model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")
    image = preprocess(request.image)
    activations: dict[str, torch.Tensor] = {}
    handles = [
        getattr(classifier_model, name).register_forward_hook(lambda _module, _inputs, output, layer=name: activations.__setitem__(layer, output.detach()))
        for name, _, _ in LAYERS
    ]
    handles.append(classifier_model.classifier.relu.register_forward_hook(
        lambda _module, _inputs, output: activations.__setitem__("classifier", output.detach())
    ))
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            logits = classifier_model(image)
            probabilities = torch.softmax(logits, dim=1)[0]
    finally:
        for handle in handles:
            handle.remove()
    elapsed_ms = (time.perf_counter() - start) * 1000
    top = torch.topk(probabilities, k=min(4, len(class_names)))
    predictions = [
        {"label": class_names[int(index)], "confidence": float(score)}
        for score, index in zip(top.values, top.indices)
    ]
    best = predictions[0]
    maps = [feature_payload(activations[key], key, label, shape) for key, label, shape in LAYERS]
    layer_activations: dict[str, list[float]] = {}
    for name in ("stem", "stage2", "stage3"):
        channels = activations[name][0].mean(dim=(-2, -1))[:8]
        layer_activations[name] = (channels / channels.max().clamp_min(1e-8)).cpu().tolist()
    dense_channels = activations["classifier"][0, :8]
    dense = (dense_channels / dense_channels.max().clamp_min(1e-8)).cpu().tolist()
    return {
        "prediction": best["label"],
        "confidence": best["confidence"],
        "predictions": predictions,
        "classes": class_names,
        "class_probabilities": probabilities.cpu().tolist(),
        "layer_activations": {**layer_activations, "classifier": dense},
        "feature_maps": maps,
        "inference_ms": elapsed_ms,
    }


@app.post("/api/compare")
def compare(request: ComparisonRequest) -> dict[str, object]:
    if siamese_model is None:
        raise HTTPException(status_code=503, detail="Benzerlik modeli henüz yüklenmedi.")
    image1 = preprocess(request.image1)
    image2 = preprocess(request.image2)
    start = time.perf_counter()
    with torch.inference_mode():
        embedding1, embedding2, layer_activations = siamese_model.forward_with_activations(image1, image2)
        distance = float(F.pairwise_distance(embedding1, embedding2).item())
    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "distance": distance,
        "similarity": max(0.0, min(1.0, 1.0 - distance / 2.0)),
        "same_class": distance < 0.5,
        "threshold": 0.5,
        "embedding1": embedding1[0].cpu().tolist(),
        "embedding2": embedding2[0].cpu().tolist(),
        "layer_activations": {name: values.cpu().tolist() for name, values in layer_activations.items()},
        "inference_ms": elapsed_ms,
    }
