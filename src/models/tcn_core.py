# src/models/tcn_core.py
import torch
import torch.nn as nn

class ChannelLayerNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)
    def forward(self, x):
        return self.ln(x.transpose(1,2)).transpose(1,2)

class TemporalBlock(nn.Module):
    def __init__(self, cin, cout, k, dil, drop):
        super().__init__()
        pad = (k-1)*dil
        self.net = nn.Sequential(
            nn.ConstantPad1d((pad,0), 0.0),
            nn.Conv1d(cin, cout, k, dilation=dil),
            nn.GELU(), ChannelLayerNorm(cout), nn.Dropout(drop),
            nn.ConstantPad1d((pad,0), 0.0),
            nn.Conv1d(cout, cout, k, dilation=dil),
            nn.GELU(), ChannelLayerNorm(cout), nn.Dropout(drop)
        )
        self.down = nn.Conv1d(cin, cout, 1) if cin!=cout else nn.Identity()
    def forward(self, x):
        return self.net(x) + self.down(x)

class GaussianRBFFeatures(nn.Module):
    def __init__(self, bands, sigma, v_max):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0,1,bands), persistent=False)
        self.sigma = sigma
        self.v_max = v_max
        self.out_dim = bands
    def forward(self, v):
        vn = v / self.v_max
        diff = vn.unsqueeze(-1) - self.mu
        return torch.exp(-0.5 * (diff/self.sigma)**2)

class TCNBackbone(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        du = cfg["model"]["dense_units"]; drop = cfg["model"]["dropout"]
        layers=[]; d=in_dim
        for u in du: layers += [nn.Linear(d,u), nn.BatchNorm1d(u), nn.GELU(), nn.Dropout(drop)]; d=u
        self.mlp = nn.Sequential(*layers)
        # RBF PE
        bands = cfg["model"]["gaussian_bands"]; sigma = cfg["model"]["gaussian_sigma"]; v_max = cfg["pchip"]["v_max"]
        self.register_buffer("rbf_mu", torch.linspace(0,1,bands), persistent=False)
        self.rbf_sigma = sigma; self.v_max = v_max
        ch = du[-1] + bands
        f,k = cfg["model"]["filters"], cfg["model"]["kernel"]
        self.tcn = nn.Sequential(
            TemporalBlock(ch, f, k, 1, drop),
            TemporalBlock(f,  f, k, 2, drop),
            TemporalBlock(f,  f, k, 4, drop),
            TemporalBlock(f,  f, k, 8, drop),
        )
        self.out = nn.Linear(f, 1)

    def rbf(self, v):
        vn = v / self.v_max
        diff = vn.unsqueeze(-1) - self.rbf_mu
        return torch.exp(-0.5 * (diff/self.rbf_sigma)**2)

    def forward(self, Xc, v):
        p  = self.mlp(Xc).unsqueeze(1).expand(-1, v.shape[1], -1)
        ve = self.rbf(v)
        x  = torch.cat([p, ve], dim=-1).transpose(1,2)
        x  = self.tcn(x).transpose(1,2)
        return self.out(x).squeeze(-1)
