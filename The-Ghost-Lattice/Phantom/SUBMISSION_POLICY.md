# Submission policy (mandatory)

Every open Numerai round gets TWO submissions, one per model slot. Never submit only one.

## Model slots

- `starlabxai` (id `cfcff807-6e50-440e-be50-74b52758054c`): baseline ridge on 100 raw features.
- `phantom` (id `e0fb9591-2169-4c2a-8644-1df5f576da09`): best Ghost-Lattice (CP28, projection off).

## Steps for each open round N

1. Refresh live data:
   `python fetch_numerai_data.py --live`
2. Build starlabxai file:
   `python write_live_submission.py --round N --upload --model-id cfcff807-6e50-440e-be50-74b52758054c`
3. Build phantom file with the standardised CP28 readout (refit; do not use the stale archived weights):
   `python generate_round1409.py --round N --live-era <YYYY-MM-DD> --live ../../data/Numerai/v6.0/live.parquet --refit --out submissions/phantom_roundN.csv --meta submissions/phantom_roundN_meta.json`
4. Upload phantom file:
   use `upload_predictions` with model id `e0fb9591-2169-4c2a-8644-1df5f576da09` and the round data datestamp.
5. Log both in `submissions/submission_log.json`.

## Rules

- Always submit both slots. Do not skip phantom.
- Past rounds cannot take new uploads. Submit only open rounds.
- Keep `live_submit.py` untouched.
- Do not disturb `code/`.
- Record submission ids and filenames in `submission_log.json`.

## Current status

- starlabxai submitted: 1412, 1414, 1418, 1419, 1421, 1422, 1424, 1425, 1427, 1428.
- phantom submitted: 1422, 1423, 1424, 1425, 1427, 1428 (1427 and 1428 use the standardised readout). Earlier rounds were closed.