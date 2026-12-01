"""Section 1 · the pipeline you optimise.

Tag: compile — add torch.compile(model) for inference on top of no_sync.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

_NORM_CACHE: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess_on_device(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    key = (str(x.device), x.dtype)
    if key not in _NORM_CACHE:
        mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        _NORM_CACHE[key] = (mean, std)
    mean, std = _NORM_CACHE[key]
    return x.sub_(mean).div_(std)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), int(self.y[i])


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.to(memory_format=torch.channels_last)
    model.train()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_tensors = []
    for x, y in loader:
        x = _preprocess_on_device(x.to(device)).to(memory_format=torch.channels_last)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    return [float(v) for v in torch.stack(loss_tensors).cpu().tolist()]


def prepare_for_inference(model, device):
    m = model.to(device=device, memory_format=torch.channels_last).eval()
    return torch.compile(m) if device.type == 'cuda' else m


@torch.no_grad()
def infer_step(model, x):
    x = _preprocess_on_device(x).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(x.device.type == "cuda")):
        return model(x)
