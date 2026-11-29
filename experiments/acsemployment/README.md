# ACSEmployment experiment

The round-two protocol is defined by [manifest.json](./manifest.json), separate
from the ACSIncome manifest. It explicitly records ACSEmployment, California,
the 2018 person survey, the 10,000-row sample, `RAC1P` as both a sensitive
feature and group definition, and the original ACSIncome calibration for `R`.
`R` is intentionally not recalibrated for this dataset.

Before starting the long run, commit the runner and manifest and confirm that
`git status` is clean. The provenance records the commit and `git_dirty=false`.
The verbose loader output is saved in `logs/acsemployment.log`.

The resumable outputs are written under the ignored `reproduction/` directory:

```powershell
New-Item -ItemType Directory -Force experiments\acsemployment\logs | Out-Null
python -u scripts\run_acsemployment_round2.py `
  --out-dir experiments\acsemployment\reproduction `
  *> experiments\acsemployment\logs\acsemployment.log
python scripts\analyze_round2.py `
  experiments\acsemployment\reproduction\per_seed.csv `
  --manifest experiments\acsemployment\manifest.json `
  --output-dir experiments\acsemployment\reproduction
```

Do not place raw datasets here. Configure them with `FALCON_DATA_DIR` as
documented in [../../data/README.md](../../data/README.md).
