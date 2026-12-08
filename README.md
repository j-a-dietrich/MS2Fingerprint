# MS2Fingerprint

![MS2Fingerprint](assets/logo.jpg)

MS2Fingerprint predicts chemical fingerprints (of different kinds) from tandem mass spectrometry (MS2) data. It does so by predicting substructures and subformulas as an intermediate step.

---

# ✨ Why use MS2Fingerprint?
- ➕➖ Predicts fingerprints from spectra measured in positive and negative mode
- ⚡ Predicts XXX spectra per second
- 🔝 Shows results comparable with other state-of-the-art tools (see benchmarks)
- 🆓 MS2Fingerprint is completely open source (do with it whatever you want)

# 🛠 Installation

```bash
conda create -n MS2FP python=3.10
conda activate MS2FP
```

Install PyTorch:

```bash
# if CUDA is available
pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# if no CUDA
pip install torch==2.7.1
```

Install MS2Fingerprint:

```bash
git clone https://github.com/j-a-dietrich/MS2Fingerprint
cd MS2Fingerprint
pip install -e .
```

Then download the fingerprint model you want from Zenodo and place it in `ms2_models/`:
- SIRIUS fingerprint model
- MACCS fingerprint model
- Morgan fingerprint (radius 2, 2048 bits) model

# 🚀 Quickstart

There are two model types:

| Model | Input | `cond_dim` |
|---|---|---|
| Mass model | peaks, precursor m/z, charge | 2 |
| Formula model | peaks, precursor m/z, charge, molecular formula | 3 |

The examples use the SIRIUS (CSI) models with `fp_size=5000`. For other fingerprint types, change the file name and `fp_size` to match.

### Setup

```python
import torch
from matchms.importing import load_from_mgf
from matchms.filtering import reduce_to_number_of_peaks
from ms2fp import MS2FP, featurize_spectrum

device = "cuda" if torch.cuda.is_available() else "cpu"
fp_size = 5000

def load_model(path, cond_dim):
    model = MS2FP(fp_size=fp_size, cond_dim=cond_dim)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()

def predict(model, spec, mf=None):
    """Return one probability per fingerprint bit."""
    spec = reduce_to_number_of_peaks(spec, n_max=60)
    peaks, cond, pad_mask = featurize_spectrum(spec, mf)
    with torch.no_grad():
        logits = model(peaks.to(device), cond.to(device), pad_mask.to(device))[1][0]
    return torch.sigmoid(logits).cpu().numpy()

# every spectrum needs a precursor m/z and a charge
spectra = list(load_from_mgf("my_spectra.mgf"))
```

### Mass model

```python
mass_model = load_model("ms2_models/ms2fp_mass_csi.pt", cond_dim=2)

mass_probs = {
    spec.get("feature_id"): predict(mass_model, spec)
    for spec in spectra
}
```

### Formula model

```python
formula_model = load_model("ms2_models/ms2fp_formula_csi.pt", cond_dim=3)

# feature_id -> neutral molecular formula (e.g. from SIRIUS, MSBuddy, MIST-CF)
formulas = {"1": "C8H10N4O2", "2": "C9H10ClN5O2"}

formula_probs = {
    spec.get("feature_id"): predict(formula_model, spec, formulas[spec.get("feature_id")])
    for spec in spectra
    if spec.get("feature_id") in formulas
}
```

### Binary fingerprints

```python
mass_fps = {fid: probs >= 0.5 for fid, probs in mass_probs.items()}
```

# 📬 Get in Touch
💡 Questions, ideas, or contributions? Open an issue.

# 📚 Citation
coming at some point (potentially)
