# tmv: one parameter registry, two tiers of intermediate numbers

Claim to support: every step of the pipeline is a readable, logged quantity,
and an agent can tune it. Nothing here is a second mechanism: it extends
`tomo::auto::Tune`/`settings`, `tomo::auto::report`, `jobs.rs` records and
the window's polling of them (ui/pro/agent.js, ui/pro/cryoet/live.js).

## 1. Registry (`src-tauri/src/params.rs`)
One static table `PARAMS`. Columns: `command` (tomo, sta, spa, ctf, …),
`name` (the flag without `--`), `step` (align, ctf, select, level,
reconstruct, n2n, wedge, export, run), `kind` (int, real, pair, patch,
list, choice, onoff, flag, path, text), `unit`, `default` (value, or
"auto"), `auto` (how the program chooses when not given), `min`/`max`,
`choices`, `effect` (one sentence), `audience` (`everyone` | `agent`),
`req` (for `tmv tomo --step S --req`: the JSON path of the same setting;
rows with no flag are `--req` only).
- CLI: `tmv params [command] [--json] [--metrics]`; `tmv --help` lists the
  `everyone` rows of `tmv tomo` generated from the table (marker line
  `{{TOMO_OPTIONS}}` in HELP); the agent rows appear only in `tmv params`.
- MCP: tool `tmv_params {command?, metrics?}` returns the same JSON.
- `tmv tomo --step help` adds `registry` (rows whose `req` belongs to that step).
- Every value used comes back in the result's `settings`, the given ones in
  `tuned`, and the command line is in the job record's `args`.
- New knobs (defaults = the old constants, so a run without flags is unchanged):
  max-astig, ctf-tile, phase-flip, select-sigma, select-candidates,
  select-bin, select-held.

## 2. Metrics (agent tier) and summaries (human tier)
Built in `tomo/notes.rs` from values the code already has, on top of
`auto::report(&Dataset)` (series + views) and `AutoResult`.
- Per step in the job record: `steps[i].summary` (one sentence per note,
  Chinese like the progress lines) and `steps[i].metrics` (object keyed by
  note id: align, ctf, select, level, reconstruct, n2n, wedge, export).
- Result JSON: `stepMetrics` {id: metrics}, `summaries` [ {step, id, text} ].
- stderr: each summary is printed when its step ends (CLI jobs only).
- Metric table (name, unit, meaning) is `params::METRICS`, listed by
  `tmv params --metrics [tomo]` and MCP `tmv_params metrics=true`.
- Not available because the code does not compute it: per-iteration change
  of SART/SIRT, N2N loss curve (only the final loss exists in `denoise_learn`).

## 3. Window sync
Job records are polled by agent.js (`agent_jobs`); `label()` now also hands
the newest `steps[].summary` to the dock (`dock.watch`), which shows it under
the progress line and in the finished state. Metrics stay in the record
(`tmv job ID`, `tmv_job`, `tmv app jobs id=…`). features.js rows: `params`
(cli `params`, app `params`).

## 4. Pictures and coordinates for agents
(see the section at the end, filled in with the picture JSON)
