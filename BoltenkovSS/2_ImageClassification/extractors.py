from abc import ABC, abstractmethod

import cv2
import numpy as np


class FeatureExtractor(ABC):
    @staticmethod
    def create(method: str) -> "FeatureExtractor":
        extractor = EXTRACTORS.get(method)
        if extractor is None:
            raise ValueError(f"Unknown feature extractor: {method}")
        return extractor()

    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Return one descriptor per row for a BGR image."""


class ClassicalExtractor(FeatureExtractor):
    max_side = 640
    max_features = 256

    def grayscale(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        longer_side = max(height, width)
        if longer_side <= self.max_side:
            return gray
        scale = self.max_side / longer_side
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


class SiftExtractor(ClassicalExtractor):
    def __init__(self):
        self.detector = cv2.SIFT_create(nfeatures=self.max_features)

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        _, descriptors = self.detector.detectAndCompute(self.grayscale(image), None)
        if descriptors is None:
            return np.empty((0, self.detector.descriptorSize()), dtype=np.float32)
        descriptors = descriptors[:self.max_features]
        row_sums = descriptors.sum(axis=1, keepdims=True)
        return np.sqrt(descriptors / np.maximum(row_sums, 1e-12))


class OrbExtractor(ClassicalExtractor):
    def __init__(self):
        self.detector = cv2.ORB_create(nfeatures=self.max_features)

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        _, descriptors = self.detector.detectAndCompute(self.grayscale(image), None)
        if descriptors is None:
            return np.empty((0, 8 * self.detector.descriptorSize()), dtype=np.float32)
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    def __init__(self):
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        network, weights = self.build_network()
        self.network = network.eval()
        self.preprocess = weights.transforms()

    @abstractmethod
    def build_network(self):
        """Return the network truncated at its feature map and its weight preset."""

    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        import torch
        from torchvision.transforms.functional import to_pil_image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = self.preprocess(to_pil_image(rgb)).unsqueeze(0)
        with torch.inference_mode():
            feature_maps = self.network(batch)
            descriptors = feature_maps.flatten(2).transpose(1, 2)
            descriptors = torch.nn.functional.normalize(descriptors, dim=2)
        return descriptors[0].contiguous().numpy()


class ResNet18Extractor(CnnExtractorBase):
    def build_network(self):
        from torch.nn import Sequential
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        # Keep the layer4 feature map, before average pooling and classification.
        return Sequential(*list(model.children())[:-2]), weights


class MobileNetV3SmallExtractor(CnnExtractorBase):
    def build_network(self):
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        return mobilenet_v3_small(weights=weights).features, weights


EXTRACTORS = {
    "sift": SiftExtractor,
    "orb": OrbExtractor,
    "resnet18": ResNet18Extractor,
    "mobilenet_v3_small": MobileNetV3SmallExtractor,
}
