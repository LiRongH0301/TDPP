import torch.nn as nn
from .base import BaseEncoder


class MLPEncoder(BaseEncoder):
    def __init__(self, layer_dims, drop_out=0.2, use_layer_norm=False):
        super().__init__()
        self._input_dim = layer_dims[0]
        self._feature_dim = layer_dims[-1]
        norm_layer = nn.LayerNorm if use_layer_norm else nn.BatchNorm1d
        enc = []
        for i in range(1, len(layer_dims) - 1):
            enc.append(nn.Linear(layer_dims[i - 1], layer_dims[i], bias=False))
            enc.append(norm_layer(layer_dims[i]))
            enc.append(nn.ReLU())
            if drop_out != 0.0 and i != len(layer_dims) - 2:
                enc.append(nn.Dropout(drop_out))
        enc.append(nn.Linear(layer_dims[-2], layer_dims[-1], bias=False))
        enc.append(nn.BatchNorm1d(layer_dims[-1], affine=False))
        self.encoder = nn.Sequential(*enc)
        rev_dims = layer_dims[::-1]
        dec = []
        for i in range(1, len(rev_dims) - 1):
            dec.append(nn.Linear(rev_dims[i - 1], rev_dims[i], bias=False))
            dec.append(norm_layer(rev_dims[i]))
            dec.append(nn.ReLU())
            if drop_out != 0.0 and i != len(rev_dims) - 2:
                dec.append(nn.Dropout(drop_out))
        dec.append(nn.Linear(rev_dims[-2], rev_dims[-1], bias=True))
        self.decoder = nn.Sequential(*dec)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    @property
    def feature_dim(self):
        return self._feature_dim

    @property
    def input_dim(self):
        return self._input_dim
