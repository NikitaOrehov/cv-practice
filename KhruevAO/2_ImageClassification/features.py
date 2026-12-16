"""Extract local OpenCV descriptors or local descriptors from pretrained vision backbones."""

from abc import ABC, abstractmethod
from itertools import islice

import cv2
import numpy as np

from data import read_image

METHODS = ("sift", "orb", "resnet18", "mobilenet_v3_small", "dinov2_vits14")


class FeatureExtractor(ABC):
    @staticmethod
    def create(method, device="auto", batch_size=32):
        if method in ("sift", "orb"):
            return ClassicalExtractor(method)
        if method == "dinov2_vits14":
            return DinoExtractor(device, batch_size)
        return CnnExtractorBase(method, device, batch_size)

    @abstractmethod
    def detect_and_compute(self, paths):
        """Yield one float32 descriptor matrix per image, in input order."""


def normalize_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class ClassicalExtractor(FeatureExtractor):
    def __init__(self, method):
        self.method = method
        cv2.setNumThreads(2)
        self.detector = (cv2.SIFT_create(nfeatures=400) if method == "sift"
                         else cv2.ORB_create(nfeatures=400))
        self.dimension = 128 if method == "sift" else 256

    def detect_and_compute(self, paths):
        for path in paths:
            image = read_image(path)
            from PIL import Image
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            _, descriptors = self.detector.detectAndCompute(gray, None)
            if descriptors is None:
                yield np.empty((0, self.dimension), dtype=np.float32)
            elif self.method == "orb":
                # Squared Euclidean distance between unpacked binary descriptors is Hamming distance.
                yield np.unpackbits(descriptors, axis=1).astype(np.float32)
            else:
                yield normalize_rows(descriptors)


class TorchExtractor(FeatureExtractor):
    def __init__(self, device, batch_size):
        import torch

        self.torch = torch
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        self.batch_size = batch_size

    def detect_and_compute(self, paths):
        iterator = iter(paths)
        torch = self.torch
        while batch := list(islice(iterator, self.batch_size)):
            tensor = torch.stack([self.preprocess(read_image(path)) for path in batch]).to(self.device)
            with torch.inference_mode():
                descriptors = self.encode(tensor)
                matrices = torch.nn.functional.normalize(descriptors.float(), dim=-1).cpu().numpy()
            yield from matrices

    @abstractmethod
    def encode(self, tensor):
        """Return a batch with shape (images, locations, channels)."""


class CnnExtractorBase(TorchExtractor):
    def __init__(self, method, device, batch_size):
        from torchvision import models

        super().__init__(device, batch_size)
        if method == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            model = models.resnet18(weights=weights)
            self.features = self.torch.nn.Sequential(*list(model.children())[:-2])
        elif method == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            self.features = models.mobilenet_v3_small(weights=weights).features
        else:
            raise ValueError(f"Unknown feature method: {method}")
        self.preprocess = weights.transforms()
        self.features.to(self.device).eval()

    def encode(self, tensor):
        return self.features(tensor).flatten(2).transpose(1, 2)


class DinoExtractor(TorchExtractor):
    def __init__(self, device, batch_size):
        from torchvision import transforms

        super().__init__(device, batch_size)
        self.preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        self.model = self.torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", trust_repo=True
        ).to(self.device).eval()

    def encode(self, tensor):
        return self.model.forward_features(tensor)["x_norm_patchtokens"]
