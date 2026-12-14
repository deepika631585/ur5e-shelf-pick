# Trained model

This folder holds the trained detector used in the demo.

| File | What it is |
|---|---|
| `detector_v2.pt` | final model (v2): weights and class names (`cola_can`, `snack_box`) |

The class names are stored inside the `.pt` file, so this one file is enough.
Copy it to `$HOME/shelf_pick_data/models/` before launching (see the main README).
The evaluation results for this model are in `docs/REPORT.md` and `docs/TEST_LOG.md`.
