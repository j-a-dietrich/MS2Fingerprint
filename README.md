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

The examples use the SIRIUS (CSI) models with `fp_size=5000`. For other fingerprint types, change the file name and pass the matching `fp_size` to `load_model` (default: 5000).

### Setup

```python
import torch
from matchms.importing import load_from_mgf
from ms2fp import load_model, predict

device = "cuda" if torch.cuda.is_available() else "cpu"

# every spectrum needs a precursor m/z and a charge
spectra = list(load_from_mgf("my_spectra.mgf"))
```

### Mass model

```python
mass_model = load_model("ms2_models/ms2fp_mass_csi.pt", cond_dim=2, device=device)

mass_probs = {
    spec.get("feature_id"): predict(mass_model, spec, device=device)
    for spec in spectra
}
```

### Formula model

```python
formula_model = load_model("ms2_models/ms2fp_formula_csi.pt", cond_dim=3, device=device)

# feature_id -> neutral molecular formula (e.g. from SIRIUS)
formulas = {"1": "C8H10N4O2", "2": "C9H10ClN5O2"}

formula_probs = {
    spec.get("feature_id"): predict(formula_model, spec, formulas[spec.get("feature_id")], device=device)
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
