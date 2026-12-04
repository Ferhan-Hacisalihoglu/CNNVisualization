import os
import urllib.request
import numpy as np

CLASSES = [
    "apple",
    "banana",
    "bicycle",
    "book",
    "butterfly",
    "car",
    "cat",
    "chair",
    "circle",
    "clock",
    "cloud",
    "cup",
    "envelope",
    "eyeglasses",
    "fish",
    "house",
    "ladder",
    "star",
    "sun",
    "umbrella",
]

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
N = 2000        
IMG = 28 * 28  

def fetch_first_n(cls, n):
    url = BASE + cls.replace(" ", "%20") + ".npy"
    max_bytes = 256 + n * IMG
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{max_bytes - 1}"})
    with urllib.request.urlopen(req) as r:
        buf = r.read(max_bytes)

    assert buf[:6] == b"\x93NUMPY", "Geçersiz .npy dosyası"
    if buf[6] == 1:
        start = 10 + int.from_bytes(buf[8:10], "little")
    else:
        start = 12 + int.from_bytes(buf[8:12], "little")

    data = np.frombuffer(buf[start:start + n * IMG], dtype=np.uint8)
    assert len(data) == n * IMG, f"{cls}: yeterli veri gelmedi"
    return data.reshape(-1, 28, 28)

X, y = [], []
for i, c in enumerate(CLASSES):
    imgs = fetch_first_n(c, N)
    print(f"{c}: {imgs.shape}")
    X.append(imgs)
    y.append(np.full(len(imgs), i))

X = np.concatenate(X)
y = np.concatenate(y)

np.savez_compressed("train/data.npz", X=X, y=y, classes=CLASSES)
print("Kaydedildi:", os.path.abspath("train/data.npz"), X.shape, y.shape) 