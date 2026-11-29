# Local datasets

Raw datasets are intentionally excluded from Git. The loaders use `data/` by
default; set `FALCON_DATA_DIR` to use a separate local directory instead.

The configured directory should have this layout:

```text
<FALCON_DATA_DIR>/
  2018/1-Year/       Folktables ACS person-level files and definitions
  compas/
    compas-scores-two-years.csv
```

Install `folktables` and let the ACS loaders download the 2018 1-Year person
survey files, or place the already-downloaded files in `2018/1-Year/`.
COMPAS can be obtained from the ProPublica repository:
<https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv>.

For example, in PowerShell:

```powershell
$env:FALCON_DATA_DIR = "C:\Users\<you>\Documents\Falcon\data-local"
python scripts\run_preproc_mab_real_data.py
```

Do not commit the downloaded files. The repository's default `data/` directory
is ignored except for this README.
