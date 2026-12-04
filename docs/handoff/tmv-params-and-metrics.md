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
  in English; an agent translates it from the metrics if the user wants another language) and `steps[i].metrics` (object keyed by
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

Implemented: `tmv look IMG --axis xz|yz [--at N] [--montage N|10,40,70] [--out F]`
(`src-tauri/src/look.rs`: `look_axis`, `montage`, `coordinates`). Pictures of
intermediate results come from the files the steps already write: the aligned
views (`<stack>_aligned.mrc`), STA cards (`cards/card_N.mrc`) and rounds,
tomograms at every binning: `tmv look FILE --montage 8`.

Picture JSON (single plane; `tiles[]` holds the same fields per tile of a montage):
- `axis` xy|xz|yz, `index` (the fixed coordinate), `fixed` {axis: index}, `right`/`down`
  (the image axes along the picture's right and down), `region` [x,y,w,h] voxels shown,
  `scale` picture px per voxel, `gridStep` voxels, `imageSize` [x,y,z] voxels, `png`, `open`.
- `toVoxel` {right-axis: {origin, pictureOffset, scale}, down-axis: {...}}:
  voxel = origin + (picture_px - pictureOffset) / scale (voxel indices; centres at integers).
- `coordinates` (tomograms of a tilt series made here; absent otherwise):
  `this` {path, bin, size, zOffset}; `to[]`: {name, path, scale[3], offset[3], note}.
  For another tomogram (raw, other binning, look): target voxel = scale*voxel + offset
  (`tomo::auto::look_map` on `Grid`s, not a second mapping). For `stack`: x, y are
  stack pixels, z is the depth in stack pixels from the tilt axis.
- `tmv labels` results carry `annotations` {by, at (ms), layers[{name, label, points,
  polygons, strokes, erase}], masks}; the job record keeps the result.

Not done in this slice (smallest next step each):
- Pictures that need new drawing code: CTF power spectra with the fit drawn
  (draw the 1D rotational average and fitted curve from `ctf::fit_series`'s
  tiles into a Canvas of look.rs), the fine-alignment candidate comparison
  (a bar chart of `stepMetrics.select.candidates`).
- Label layers to MRC/TIF and back (`tmv labels IMG --export-layer NAME --to F`;
  import already exists as marks.json "masks") and reading back what the user
  changed (`tmv labels IMG --read` with per-layer voxel counts and a change stamp
  from the labels file's modified time), plus live display in the window through
  a `frame` of the job record.
- Not exposed (still constants): deconvolution STRENGTH/FALLOFF (deconv.rs; the GPU
  kernel string bakes them in), N2N learning rate and patch size
  (`denoise_learn::TrainConfig` inside `pipeline::denoise`), per-iteration change of
  SART/SIRT and the N2N loss curve (not computed by the code).

## 5. Everything the CLI and MCP print is English
Progress lines are `Step k/N · label` (counters may follow the label). Each
step has a stable id and an English label (`src-tauri/src/tomo/steps.rs`,
listed under `"steps"` by `tmv params --json`): align, ctf, preview, tiles,
views, level, reconstruct, n2n, denoise, deconv, wedge, membranes, export.
Job records: `steps[i]` = {name "Step k", index k, label, id, at, seconds,
load, summary, metrics}; `jobs::note` matches a note to its step by `index`.
Result changes (old -> new): `timings[i][0]` first word of the Chinese label
(e.g. "倾转对齐", "CTF", "对齐预览", "重构") -> the step id; `done` entries
("精对齐", "自动展平", "N2N 降噪", "去缺失楔", "去缺失楔（同时降噪）") ->
fine_align, flatten, n2n, wedge, wedge_n2n; `selection[].moves[0]` "去掉 +50°"
-> "leave out +50°"; per-view `why` and the verdict reasons, warnings, notes,
errors and hints -> English text. Cancelled jobs fail with the error text
"Cancelled" (the window accepts "Cancelled" and the old "已取消").
Kept Chinese on purpose: label-layer default names that are data in saved
label files ("膜", "囊泡", "微管", "标签 N"), see the final report.
