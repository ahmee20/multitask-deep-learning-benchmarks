import base64
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
MAX_FILES = 5

MODEL_SPECS = [
    {
        "name": "Pretrained ResNet18",
        "state_path": BASE_DIR / "cifar10_resnet18_state_dict.pth",
        "full_path": BASE_DIR / "cifar10_resnet18_full_model.pth",
        "builder": "resnet",
        "image_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    {
        "name": "CNN + MLP Hybrid",
        "state_path": BASE_DIR / "cifar10_cnn_mlp_hybrid_state_dict.pth",
        "full_path": BASE_DIR / "cifar10_cnn_mlp_hybrid_full_model.pth",
        "builder": "hybrid",
        "image_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
    {
        "name": "Vision Transformer",
        "state_path": BASE_DIR / "cifar10_vit_state_dict.pth",
        "full_path": BASE_DIR / "cifar10_vit_full_model.pth",
        "builder": "vit",
        "image_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
]


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_resnet18():
    model = models.resnet18(weights=None)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, len(CLASS_NAMES)),
    )
    return model


class CNNMLPHybrid(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        attn_input = self.norm1(x)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=128,
        depth=4,
        num_heads=4,
        dropout=0.1,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(embed_dim, num_heads, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.dropout(x + self.pos_embed)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        return checkpoint
    if hasattr(checkpoint, "state_dict"):
        return checkpoint.state_dict()
    raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)!r}")


def build_model(builder_name):
    if builder_name == "resnet":
        return build_resnet18()
    if builder_name == "hybrid":
        return CNNMLPHybrid(num_classes=len(CLASS_NAMES))
    if builder_name == "vit":
        return VisionTransformer(num_classes=len(CLASS_NAMES))
    raise ValueError(f"Unknown builder: {builder_name}")


def load_single_model(spec):
    model = build_model(spec["builder"])

    checkpoint_path = spec["state_path"] if spec["state_path"].exists() else spec["full_path"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Could not find '{spec['state_path'].name}' or '{spec['full_path'].name}'"
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(extract_state_dict(checkpoint))
    model.to(device)
    model.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((spec["image_size"], spec["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec["mean"], std=spec["std"]),
        ]
    )

    return {
        "name": spec["name"],
        "model": model,
        "preprocess": preprocess,
        "image_size": spec["image_size"],
    }


loaded_models = [load_single_model(spec) for spec in MODEL_SPECS]


def run_single_prediction(model_bundle, image):
    tensor = model_bundle["preprocess"](image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model_bundle["model"](tensor)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_idx = probabilities.max(dim=1)

    return {
        "model_name": model_bundle["name"],
        "label": CLASS_NAMES[predicted_idx.item()],
        "confidence": round(confidence.item() * 100, 2),
    }


def predict_image(file_storage):
    image_bytes = file_storage.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    predictions = [run_single_prediction(model_bundle, image) for model_bundle in loaded_models]

    file_storage.stream.seek(0)

    return {
        "filename": file_storage.filename,
        "image_data": base64.b64encode(image_bytes).decode("utf-8"),
        "predictions": predictions,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    error = None

    if request.method == "POST":
        files = [file for file in request.files.getlist("images") if file and file.filename]

        if not files:
            error = "Please upload at least 1 image."
        elif len(files) > MAX_FILES:
            error = f"You can upload a maximum of {MAX_FILES} images at a time."
        else:
            try:
                results = [predict_image(file) for file in files]
            except Exception as exc:
                error = f"Prediction failed: {exc}"

    return render_template(
        "cifar10_classifier.html",
        results=results,
        error=error,
        max_files=MAX_FILES,
        device=str(device).upper(),
        model_count=len(loaded_models),
        model_names=[model["name"] for model in loaded_models],
    )


if __name__ == "__main__":
    app.run(debug=True)
