"""Inference for the AI-image detector (final Step 3 model).

The architecture and preprocessing mirror ai_image_detector_step3_retune.ipynb:
fully convolutional CNN (4 stages x 2 convs, widths 32-256), global average pooling,
linear head, uint8 input normalized inside the model, label 0 = real, 1 = fake.

Usage from the command line:
    python detector.py path/to/image.jpg [more images ...]
"""
import glob
import io
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

CROP = 224        # crop size used in training and evaluation
JPEG_Q = 96       # all training images were JPEG q96 (reals as stored, fakes re-encoded)
MAX_CROPS = 9     # crops per image at test time (3x3 grid), probabilities are averaged
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


# ---------------------------------------------------------------- model (same as the notebook)
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, n_convs=2):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += [nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out_ch),
                       nn.LeakyReLU(0.1, inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class GlobalPool(nn.Module):
    def __init__(self, mode='avg'):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        avg = x.mean(dim=(2, 3))
        return avg if self.mode == 'avg' else torch.cat([avg, x.amax(dim=(2, 3))], dim=1)


class InputNorm(nn.Module):
    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return (x.float() - self.mean) / self.std


class DetectorCNN(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), pool='avg', num_classes=2, convs_per_stage=2, fc_hidden=0):
        super().__init__()
        self.norm = InputNorm()
        stages, in_ch = [], 3
        for i, w in enumerate(widths):
            if i > 0:
                stages.append(nn.MaxPool2d(2))
            stages.append(ConvBlock(in_ch, w, n_convs=convs_per_stage))
            in_ch = w
        self.features = nn.Sequential(*stages)
        self.pool = GlobalPool(pool)
        feat_dim = in_ch * (2 if pool == 'avgmax' else 1)
        self.dropout = nn.Identity()
        if fc_hidden > 0:
            self.fc = nn.Sequential(nn.Linear(feat_dim, fc_hidden), nn.LeakyReLU(0.1, inplace=True),
                                    nn.Linear(fc_hidden, num_classes))
        else:
            self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        return self.fc(self.dropout(self.pool(self.features(self.norm(x)))))


# ---------------------------------------------------------------- loading
def load_models(model_dir=MODEL_DIR):
    """Loads every *.pth in model_dir (e.g. the 3 seeds). Their predictions are averaged."""
    paths = sorted(glob.glob(os.path.join(model_dir, '*.pth')))
    if not paths:
        raise FileNotFoundError(f"No .pth checkpoint in {model_dir}. See README.md, 'Add the trained model'.")
    models = []
    for p in paths:
        m = DetectorCNN()
        m.load_state_dict(torch.load(p, map_location='cpu', weights_only=True))
        models.append(m.eval())
    return models, [os.path.basename(p) for p in paths]


# ---------------------------------------------------------------- preprocessing
def to_training_format(img: Image.Image):
    """Match the training data: every training image was an RGB JPEG at quality 96.
    JPEG uploads are kept as they are; anything else (PNG, WebP, ...) is encoded once at q96."""
    reencoded = img.format != 'JPEG'
    if reencoded:
        buf = io.BytesIO()
        img.convert('RGB').save(buf, 'JPEG', quality=JPEG_Q)
        img = Image.open(io.BytesIO(buf.getvalue()))
    return np.asarray(img.convert('RGB'), dtype=np.uint8), reencoded


def native_crops(arr, crop=CROP, max_crops=MAX_CROPS):
    """Native-resolution crops (no resizing, as in training) spread over the image on a grid.
    Images smaller than the crop are used whole: the network is fully convolutional."""
    h, w = arr.shape[:2]
    if h < crop or w < crop:
        return [arr]
    n = int(round(max_crops ** 0.5))
    ys = np.unique(np.linspace(0, h - crop, n).astype(int))
    xs = np.unique(np.linspace(0, w - crop, n).astype(int))
    return [arr[y:y + crop, x:x + crop] for y in ys for x in xs]


@torch.no_grad()
def predict(img: Image.Image, models):
    """Returns P(AI-generated) averaged over crops and models, plus details."""
    arr, reencoded = to_training_format(img)
    crops = native_crops(arr)
    x = torch.from_numpy(np.stack([np.ascontiguousarray(c) for c in crops])).permute(0, 3, 1, 2)
    per_model = [torch.softmax(m(x), dim=1)[:, 1] for m in models]   # (n_crops,) each
    probs = torch.stack(per_model)                                     # (n_models, n_crops)
    return dict(p_fake=float(probs.mean()),
                per_crop=probs.mean(0).tolist(),
                n_crops=len(crops),
                n_models=len(models),
                size=arr.shape[1::-1],
                reencoded=reencoded)


if __name__ == '__main__':
    models, names = load_models()
    print(f"loaded {len(models)} model(s): {', '.join(names)}")
    for path in sys.argv[1:]:
        r = predict(Image.open(path), models)
        label = 'AI-generated' if r['p_fake'] >= 0.5 else 'real'
        print(f"{path}: {label}  P(AI)={r['p_fake']:.3f}  ({r['n_crops']} crops, {r['size'][0]}x{r['size'][1]})")
