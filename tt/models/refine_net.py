import torch
from torch import nn
import torch.nn.functional as F


def block(inside, out):
    return nn.Sequential(nn.Conv2d(inside, out, 3, padding=1), nn.LeakyReLU(.1),
                         nn.Conv2d(out, out, 3, padding=1), nn.LeakyReLU(.1))


class RefineNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        bins, base = cfg.get("event_bins", 5), cfg.get("base_channels", 32)
        self.encoders = nn.ModuleList([block(9+2*bins, base), block(base, 2*base),
                                       block(2*base, 4*base), block(4*base, 8*base)])
        self.gates = nn.ModuleList([nn.Sequential(nn.Conv2d(10, c, 3, padding=1), nn.Sigmoid())
                                   for c in (base, 2*base, 4*base, 8*base)])
        self.decoders = nn.ModuleList([block(12*base, 4*base), block(6*base, 2*base), block(3*base, base)])
        self.output = nn.Conv2d(base, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, fused, I0, I1, ev0, ev1, masks):
        x = torch.cat((fused, I0, I1, ev0, ev1), 1)
        saved = []
        for i, (encoder, gate) in enumerate(zip(self.encoders, self.gates)):
            if i: x = F.avg_pool2d(x, 2)
            x = encoder(x)
            x = x*(1+gate(F.interpolate(masks, x.shape[-2:], mode="bilinear", align_corners=True)))
            saved.append(x)
        for decoder, skip in zip(self.decoders, reversed(saved[:-1])):
            x = decoder(torch.cat((F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=True), skip), 1))
        return fused+self.output(x)
