# Table-to-Table Translation: English → Telugu / Hindi

**Independent Study · Monsoon 2026**
Surya Teja Thodupunuri · 2025701054 · suryateja.t@research.iiit.ac.in

## Folder structure

| Folder | Contents |
|---|---|
| `data/` | English specification tables (JSON): `train/`, `dev/`, `test/` |
| `scripts/` | All code: data collection, translation, back-translation, evaluation, figures |
| `model_setup/` | Scripts to serve the models on GPUs. See [`model_setup/README.md`](model_setup/README.md) |
| `results/` | Scores (CSV) and all model outputs (`results/outputs/`) |
| `figures/` | Main figures |
| `report/` | Final report (PDF) |
| `PPT's/` | Final presentation and literature survey |

## Quick start

On the first run, `run_all.sh` creates the virtual environment `venv_is/` and installs `req.txt` automatically.

```bash
# with the model 1 servers running
bash run_all.sh --model1 qwen3.5-9b

# with the model 2 servers running
bash run_all.sh --model2 gemma4-12b

# recompute the scores and figures from the saved outputs
bash run_all.sh --eval-only
```

Run `bash run_all.sh --help` to see all options.
