from abc import ABC, abstractmethod
import torch.nn as nn


class BaseEncoder(nn.Module, ABC):
    @abstractmethod
    def encode(self, x):
        pass

    @abstractmethod
    def decode(self, z):
        pass

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        pass

    @property
    @abstractmethod
    def input_dim(self) -> int:
        pass
