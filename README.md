# Validation-Optimized Stacked Multimodal Learning for Bangla Fake-News Detection

Reproducibility code and checksummed aggregate results package for **V5.4**.

> **No restricted raw media or third-party article texts are redistributed in this package.**
> Obtain source datasets directly from their official publishers under their respective terms.

## Datasets (Official Sources)
- **MultiBanFakeDetect V1**: Mendeley Data — https://doi.org/10.17632/k5pbz9795f.1
- **BanFakeMM V1**: Mendeley Data — https://doi.org/10.17632/3r9s7wfbh5.1
- **Fakeddit (metadata)**: https://github.com/entitize/Fakeddit
- **FakeNewsNet (canonical metadata)**: https://github.com/KaiDMML/FakeNewsNet (commit `654361e1c8d5baa751baf1dac5032df621652280`)

## Repository Structure
- `src/` — Modular V4 pipeline (`core.py`, `data.py`, `design.py`, `models.py`, `evaluate.py`, `report.py`, `workflow.py`, `external.py`, `preflight.py`, `gate.py`, `reconcile.py`, `cli.py`)
- `protocol.json`, `primary_release_v1.json` — Frozen hyperparameters, model revisions, OCR dictionary SHA-256 pins, and release metadata
- `tests/` — Unit and data-leakage regression tests (`pytest`)
- `audit/` — Standalone CPU verification and plotting scripts (`verify.py`, `internal.py`, `plot11.py`, `plot21.py`)
- `results_summary/` — Checksummed aggregate result CSVs and JSON metadata (V4 internal + BanFakeMM + V5.4 stratified audits)
- `requirements_v4.txt`, `audit/verification_requirements.txt` — Pinned dependencies
- `SHA256SUMS.txt` — File integrity manifest

## Pinned Environments & Run Records
- **Internal V4 run (`55fedd2eaa7c0ba1`)**: 2× NVIDIA Tesla T4, CUDA 12.6, PyTorch `2.7.1`, Transformers `4.55.4`, Sentence-Transformers `5.1.0`, scikit-learn `1.6.1`, SciPy `1.15.3`, NumPy `2.2.6`, pandas `2.2.3`, Tesseract `5.3.0` (`--oem 1 --psm 11`, `ben+eng` `tessdata_fast` commit `65727574dfcd264acbb0c3e07860e4e9e9b22185`). Wall-clock: `14,709 s`. Protocol SHA-256 prefix: `3f01d70bc17cfe88`.
- **BanFakeMM 4-task run (V5.1)**: PyTorch `2.11.0+cu130`, Transformers `5.20.2`, Tesseract `5.3.4`. 30 fits in `1,700.95 s`. Protocol SHA-256 prefix: `c58f063bc8999c24`.

## Verification Commands (CPU)
```bash
# 1. Run leakage and unit regression tests
python -m pip install -r requirements_v4.txt
pytest tests/

# 2. Verify checksums of this package
sha256sum -c SHA256SUMS.txt

# 3. Recompute metrics from archived private prediction ZIPs (when obtained with permission)
python -m pip install -r audit/verification_requirements.txt
python audit/verify.py /path/to/V5_1_EXTERNAL_SCIENTIFIC_RESULTS.zip audit/
python audit/internal.py "/path/to/V4_RESUME (1).zip" audit/
```

## Pre-Submission Public Deposition (Elsevier Policy — Do BEFORE Submitting)
1. Initialize a GitHub repository and push this `code_repository/` directory:
   ```bash
   git init && git add . && git commit -m "Release V5.4 reproducibility code and aggregate results"
   gh repo create bangla-fakenews-multimodal-stack --public --source=. --push
   git tag v5.4.0 && git push origin v5.4.0
   ```
2. Connect the repository at https://zenodo.org (Settings → GitHub), create a GitHub Release for `v5.4.0`, choose a license (e.g., MIT for code / CC-BY-4.0 for aggregate tables), and paste the minted GitHub URL + Zenodo DOI into the manuscript's **Code Availability** section *prior to* clicking Submit on Elsevier.
