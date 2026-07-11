# Depositing the code/data package for a citable DOI

You have two equivalent routes. Both give you a permanent DOI you can put in the
paper's Reproducibility section. Route A (GitHub + Zenodo) is best if you want
the code browsable and versioned; Route B (direct Zenodo upload) is fastest.

The package to deposit is `energy-aware-anomaly-detection.zip` (the full
reproduction bundle: src/, reproduce/, data/seqbanks/, all result CSVs, figures,
and download scripts).

--------------------------------------------------------------------------------
## Route A — GitHub release linked to Zenodo (recommended)
1. Create a new public GitHub repo, e.g. `energy-aware-anomaly-detection`, and
   push the unpacked contents of `energy-aware-anomaly-detection.zip` to it.
   Include `CITATION.cff` and `.zenodo.json` (both in this folder) at the repo root.
2. Go to https://zenodo.org, log in with your GitHub account, open
   Account -> "GitHub", and flip the switch ON for the new repository.
3. Back on GitHub, publish a release (e.g. tag `v1.0.0`). Zenodo automatically
   archives that release and mints a DOI within a minute or two.
4. Copy the DOI from your Zenodo dashboard (it looks like `10.5281/zenodo.NNNNNNN`).
5. Tell me the DOI and I will wire it into the manuscript's Reproducibility
   section and the title-page footnote, then rebuild the PDF and Word file.
   The `.zenodo.json` here pre-fills the title, author (you, with ORCID),
   license, keywords, and links this deposit to the source paper's DOI.

--------------------------------------------------------------------------------
## Route B — direct upload to Zenodo (fastest, no GitHub)
1. Go to https://zenodo.org/uploads/new (log in / create a free account).
2. Drag in `energy-aware-anomaly-detection.zip`.
3. Fill the form (or use these values, which match `.zenodo.json`):
     - Upload type: Software
     - Title: Energy-Aware Ensemble-Histogram Anomaly Detection: code and
       reproduction package
     - Authors: Ramadan, Rabie A.  (ORCID 0000-0002-0281-9381),
       University of Nizwa, Oman
     - License: MIT (or your preference)
     - Related identifier: "is supplement to" DOI 10.1109/ACCESS.2025.3648738
4. Click Publish. Zenodo mints the DOI immediately.
5. Send me the DOI and I will insert it into the paper and rebuild.

--------------------------------------------------------------------------------
## Reserve-a-DOI option (cite before you publish)
Zenodo lets you "Reserve DOI" in the upload form BEFORE publishing, so the DOI
can appear in the submitted PDF. If you do this, send me the reserved DOI now and
I will put it in the manuscript; then publish the deposit any time before the
paper goes to print.

## Files in this folder
  CITATION.cff    - citation metadata (GitHub renders a "Cite this repository" button)
  .zenodo.json    - Zenodo deposit metadata (auto-read on GitHub-release archival)
  (place both at the root of the repo / include alongside the zip)

## Note on license
The metadata declares MIT. If you prefer a different license (e.g. CC-BY-4.0 for
the data, Apache-2.0 for the code), tell me and I will update CITATION.cff and
.zenodo.json before you deposit.
