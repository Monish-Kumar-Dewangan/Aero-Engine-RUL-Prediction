# Dataset setup: NASA C-MAPSS

## What the dataset is
- Name: "Turbofan Engine Degradation Simulation Data Set" (C-MAPSS: Commercial Modular Aero-Propulsion System Simulation).
- Publisher: NASA, Prognostics Center of Excellence (Ames Research Center), in its Prognostics Data Repository.
- It is SIMULATED data from a turbofan engine model, not recordings from engines in service.
- Cite the dataset as requested on NASA DASHlink: A. Saxena and K. Goebel (2008), “Turbofan Engine Degradation
  Simulation Data Set,” NASA Ames Prognostics Data Repository, NASA Ames, Moffett Field, CA. The associated PHM 2008
  paper is by A. Saxena, K. Goebel, D. Simon, and N. Eklund, “Damage Propagation Modeling for Aircraft Engine
  Run-to-Failure Simulation,” Proceedings of the 1st International Conference on Prognostics and Health Management
  (PHM08), Denver, October 2008. See the linked [NASA paper record](https://c3.ndc.nasa.gov/dashlink/resources/740/).

## Where to get it
NASA's dataset page identifies the public archive as **CMAPSS Jet Engine Simulated Data** and provides the
`CMAPSSData.zip` resource: [NASA Open Data Portal dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
The [NASA DASHlink turbofan dataset page](https://c3.ndc.nasa.gov/dashlink/resources/139/) describes the four
simulated subsets and asks users to cite Saxena and Goebel (2008). NASA's catalog currently says the dataset licence
is not specified; do not describe it as having a particular open-source licence. This project does not download data
automatically. If you use an unofficial mirror, treat it as unverified and check its files and column count.

## What you need (three file types per subset)
The subsets are FD001, FD002, FD003 and FD004. For the subset set in `config.yaml` (`subset:`, default FD001) you
need exactly these three files, with these exact names:

| File | Content |
|---|---|
| `train_FD001.txt` | Full run-to-failure histories of the training engines |
| `test_FD001.txt` | Histories of the test engines, cut some time before failure |
| `RUL_FD001.txt` | The true remaining life of each test engine at the end of its history |

Each `train_` and `test_` file has 26 space-separated columns and no header: unit number, cycle, 3 operating
settings, 21 sensors. Replace FD001 with FD002, FD003 or FD004 for the other subsets.

## Where to put them
Copy the files directly into `data/raw/` (not into a sub-folder). Keep the file names unchanged.

## How to confirm
```
python scripts/check_data.py            # the subset in config.yaml
python scripts/check_data.py --all      # all four subsets
```
`check_data.py` only checks that each file exists, is a file and is not empty; it never opens them, and it exits with
0 (all found), 1 (something missing) or 2 (configuration problem). The 26-column format is checked when the data is loaded, for example by `python -m src.data_loader`, which also prints the engine count and lifetimes. In this audit, the real-data loaders parsed all four subsets and found matching test-engine/RUL counts; see `docs/audit/FINAL_AUDIT_REPORT.md` and `docs/audit/FINAL_AUDIT_V2.md`.

## Audit of the local copy
The current workspace contains all 12 expected files and they parsed successfully for FD001–FD004. This structural check does not independently prove where the local files were obtained or their licence terms. The submission ZIP intentionally omits all raw data; the result summary remains in `README.md`, `docs/audit/FINAL_AUDIT_REPORT.md`, and `docs/audit/FINAL_AUDIT_V2.md`.

## Rules for the files
- Never edit the files by hand, and never put other files in `data/raw/`.
- The test files are read only by `src/evaluate.py` (and by `scripts/make_samples.py --source test`, which refuses to
  run until evaluation is complete). Nothing may read them during training, tuning or model selection.
- Data files are never committed or shipped (`.gitignore` excludes them).
