# Results Directory & Dataset Attribution (ODC-By 1.0)

While software code in this repository is licensed under the MIT License (`../LICENSE`), summary tables, subject splits, confusion-matrix statistics, and benchmark outputs in `results/` derived from the **PhysioNet EEG Motor Movement/Imagery Database (`eegmmidb` v1.0.0)** (<https://physionet.org/content/eegmmidb/1.0.0/>) are subject to the **Open Data Commons Attribution License v1.0 (ODC-By 1.0)** (<https://opendatacommons.org/licenses/by/1.0/>). No raw EDF recordings or `.npz` trial caches are redistributed here.

Any reuse or redistribution of these EEG-derived outputs must provide attribution to the dataset creators and host platform:

1. **BCI2000 / EEGMMIDB:** G. Schalk, D. J. McFarland, T. Hinterberger, N. Birbaumer, and J. R. Wolpaw, "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System," *IEEE Transactions on Biomedical Engineering*, vol. 51, no. 6, pp. 1034–1043, 2004, DOI `10.1109/TBME.2004.827072` (<https://www.bci2000.org>).
2. **PhysioNet / PhysioBank:** A. L. Goldberger, L. A. N. Amaral, L. Glass, J. M. Hausdorff, P. Ch. Ivanov, R. G. Mark, J. E. Mietus, G. B. Moody, C.-K. Peng, and H. E. Stanley, "PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals," *Circulation*, vol. 101, no. 23, pp. e215–e220, 2000, DOI `10.1161/01.CIR.101.23.e215`.

## Literature Verification Metadata
- [`literature_verification.csv`](literature_verification.csv): Metadata-only provenance ledger for all 29 cited references (BibTeX key, authors, year, venue, DOI/URL, verification method, consulted level, date checked), without redistributed third-party abstracts or full-text excerpts. Raw local verification JSONs (`verified_sources.json`, `extra_verified.json`) and cached OA full texts are excluded from git and regenerated locally by running `scripts/03_fetch_and_verify_literature.py` (with `CONTACT_EMAIL` set).
