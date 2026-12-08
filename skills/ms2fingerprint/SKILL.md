---
name: ms2fingerprint
description: Predict molecular fingerprints (SIRIUS/CSI, MACCS, Morgan) from tandem mass spectrometry (MS2) spectra with the MS2Fingerprint Python package (ms2fp). Use this skill whenever the user wants fingerprints from MS/MS data or .mgf files, asks to install or run MS2Fingerprint, or is working on metabolite or small-molecule annotation where predicting structural fingerprints from spectra would help, even if they don't name the tool.
---

# MS2Fingerprint

MS2Fingerprint predicts chemical fingerprints from MS2 spectra, using substructure and subformula prediction as an intermediate step. It handles both positive and negative mode.

Repository: https://github.com/j-a-dietrich/MS2Fingerprint

## Installation

Check whether `ms2fp` already imports before installing.

```bash
conda create -n MS2FP python=3.10
conda activate MS2FP
git clone https://github.com/j-a-dietrich/MS2Fingerprint
cd MS2Fingerprint
pip install -e .
```

Model weights are not part of the install steps. Download the needed model from https://zenodo.org/records/24970820 and place it in `ms2_models/`.

## Choose a model

First, the fingerprint type:

| Fingerprint | Model name on Zenodo | `fp_size` |
|---|---|---|
| SIRIUS (CSI) | `csi` | 5000 (default) |
| MACCS | `tox21` | 167 |
| Morgan (radius 2) | `massspecgym` or `spectraverse` | 2048 |

Second, the input type:

| Model | Input | `cond_dim` |
|---|---|---|
| Mass | peaks, precursor m/z, charge | 2 |
| Formula | peaks, precursor m/z, charge, neutral molecular formula | 3 |

Use the formula model when a molecular formula is available for the spectrum (e.g. from SIRIUS, MSBuddy, MIST-CF, or by user). Otherwise use the mass model. Never make up a formula.

The CSI files are `ms2fp_mass_csi.pt` and `ms2fp_formula_csi.pt`. For other types, list `ms2_models/` to get the exact file name instead of guessing it, and pass the matching `fp_size` to `load_model`.

## Usage

### Load spectra

Every spectrum needs a precursor m/z and a charge. The examples key results by `feature_id`, so it must be present and unique. Otherwise results silently overwrite each other.

```python
import torch
from matchms.importing import load_from_mgf
from ms2fp import load_model, predict

device = "cuda" if torch.cuda.is_available() else "cpu"
spectra = list(load_from_mgf("my_spectra.mgf"))

ids = [s.get("feature_id") for s in spectra]
assert None not in ids and len(ids) == len(set(ids)), "feature_id missing or duplicated"
assert all(s.get("precursor_mz") and s.get("charge") for s in spectra), "precursor m/z or charge missing"
```

If values are missing, tell the user which spectra are affected. Don't fill in a charge without their confirmation.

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

# feature_id -> neutral molecular formula
formulas = {"1": "C8H10N4O2", "2": "C9H10ClN5O2"}  # replace with real formulas

formula_probs = {
    spec.get("feature_id"): predict(formula_model, spec, formulas[spec.get("feature_id")], device=device)
    for spec in spectra
    if spec.get("feature_id") in formulas
}
```

Spectra without a formula are skipped, so report how many were left out.

### Binary fingerprints

`predict` output is a set of per-bit probabilities. Threshold at 0.5 for binary fingerprints:

```python
mass_fps = {fid: probs >= 0.5 for fid, probs in mass_probs.items()}
```
