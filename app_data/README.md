# app_data/ - application runtime data (never committed to git)

- `smartattend.db`: SQLite database (employees, embeddings, attendance log, unknown-visitor events). Created by the app on first run.
- `unknown/`: snapshots of unknown visitors for the alert feature (Member 4 innovation).

Delete this folder to reset the app to an empty state, e.g. before recording the demo video.
