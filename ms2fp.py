import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from molmass import Formula
import numpy as np

from matchms.importing import load_from_mgf
from matchms.filtering import reduce_to_number_of_peaks

element_table = {
    "N": 0, "O": 1, "F": 2, "P": 3, "S": 4,
    "Cl": 5, "Br": 6, "I": 7, "C": 8, "H": 9,
}

class FourierMZ(nn.Module):
    def __init__(self, n_freq=48, min_wl=0.1, max_wl=2000.0):
        super().__init__()
        wl = torch.logspace(math.log10(max_wl), math.log10(min_wl), n_freq)
        
        self.register_buffer("freq", 2 * math.pi / wl)
        self.out_dim = 2 * n_freq

    def forward(self, mz):
        a = mz.unsqueeze(-1) * self.freq
        return torch.cat([a.sin(), a.cos()], dim=-1)

class PeakEncoder(nn.Module):
    def __init__(self, peak_dim=2, cond_dim=2, d_model=128,
                 nhead=4, num_layers=6, dim_ff=512, dropout=0.1, n_freq=16):
        super().__init__()
        self.cond_dim = cond_dim
        self.fourier = FourierMZ(n_freq)
        peak_in = 2 * self.fourier.out_dim + 1
        cond_in = self.fourier.out_dim + 1
        if cond_dim == 3:
            cond_in = self.fourier.out_dim + 1 + 10
            
        self.peak_proj = nn.Linear(peak_in, d_model)   # (m/z, intensity)
        self.cond_proj = nn.Linear(cond_in, d_model)   # (precursor m/z, ionmode)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)

    def forward(self, peaks, cond, pad_mask):
        mz, inten = peaks[..., 0], peaks[..., 1]
        prec, charge = cond[..., 0], cond[..., 1]            
        loss = (prec.unsqueeze(1) - mz).clamp(min=0)
        x = torch.cat([self.fourier(mz), self.fourier(loss), inten.clamp(min=0).sqrt().unsqueeze(-1)], dim=-1)
        x = self.peak_proj(x) # (B, N, D)
        
        if self.cond_dim == 3:
            formula = cond[..., 2:12]
            c = self.cond_proj(torch.cat([self.fourier(prec), torch.sign(charge).unsqueeze(-1), formula], dim=-1))
        else:
            c = self.cond_proj(torch.cat([self.fourier(prec), torch.sign(charge).unsqueeze(-1)], dim=-1))
            
        B = x.size(0)
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1)
        x = x + c.unsqueeze(1)
        cls_pad = pad_mask.new_zeros(B, 1)
        full_mask = torch.cat([cls_pad, pad_mask], dim=1)
        h = self.encoder(x, src_key_padding_mask=full_mask)
        return h[:, 0], h[:, 1:]                       

class FragmentHead(nn.Module):
    def __init__(self, d_model=128, fp_size=2048, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(), ## SiLU or ReLU
            nn.Linear(hidden, fp_size),
        )

    def forward(self, x):                # x: (B, N, D)
        return self.net(x)

class FormulaHead(nn.Module):
    def __init__(self, d_model=128, fp_size=2048, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(), ## SiLU or ReLU
            nn.Linear(hidden, 8),
        )

    def forward(self, x):
        return self.net(x)

class GlobalHead(nn.Module):
    def __init__(self, d_model=128, fp_size=2048, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(), ## SiLU or ReLU
            nn.Linear(hidden, fp_size),
        )

    def forward(self, pooled):           # (B, D)
        return self.net(pooled)

class MS2FP(nn.Module):
    def __init__(self, fp_size=2048, d_model=256, cond_dim=2):
        super().__init__()
        self.encoder = PeakEncoder(d_model=d_model, cond_dim=cond_dim)
        self.fragment_head = FragmentHead(d_model, fp_size)
        self.global_head = GlobalHead(d_model, fp_size)
        self.formula_head = FormulaHead(d_model)

    def forward(self, peaks, cond, pad_mask):
        cls, x = self.encoder(peaks, cond, pad_mask)          # (B, N, D)
        frag_logits = self.fragment_head(x) # (B, N, S)
        formula_logits = self.formula_head(x)
        global_logits = self.global_head(cls)         # (B, F)
        return frag_logits, global_logits, formula_logits


def collate_fn(batch, formula_bits=0):
    B = len(batch)
    N = 63 + formula_bits
    peaks = torch.zeros(B, N, 2)
    cond = torch.stack([b["cond"] for b in batch]) # (B, 2)

    pad_mask = torch.ones(B, N, dtype=torch.bool)            # True = padding
    for i, b in enumerate(batch):
        n = b["peaks"].shape[0]
        peaks[i, :n] = b["peaks"]
        pad_mask[i, :n] = False
    return peaks, cond, pad_mask

def featurize_spectrum(spec, mf=None):
    """Model inputs for one spectrum. Pass mf only for the formula model."""
    intensities = spec.peaks.intensities / spec.peaks.intensities.max()
    peaks = torch.stack(
        [torch.as_tensor(spec.peaks.mz), torch.as_tensor(intensities)],
        dim=1,
    )
    cond = torch.as_tensor(
        [spec.get("precursor_mz"), spec.get("charge")], dtype=torch.float32
    )
    if mf is not None:
        mf_vec = torch.as_tensor(featurize_mf(mf), dtype=torch.float32)
        cond = torch.cat([cond, mf_vec])

    return collate_fn([{"peaks": peaks, "cond": cond}])

def featurize_mf(mf):
    mf = Formula(mf)
    mf_count = np.zeros(10) 
    for element, info in mf.composition().items(): 
        if element not in element_table: 
            continue 
        mf_count[element_table[element]] += info.count 

    mf_norm = mf_count / max(mf_count) 

    return mf_norm


def load_model(path, cond_dim, fp_size=5000, device="cpu"):
    model = MS2FP(fp_size=fp_size, cond_dim=cond_dim)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()

def predict(model, spec, mf=None, device="cpu"):
    """Return one probability per fingerprint bit."""
    spec = reduce_to_number_of_peaks(spec, n_max=60)
    peaks, cond, pad_mask = featurize_spectrum(spec, mf)
    with torch.no_grad():
        logits = model(peaks.to(device), cond.to(device), pad_mask.to(device))[1][0]
    return torch.sigmoid(logits).cpu().numpy()