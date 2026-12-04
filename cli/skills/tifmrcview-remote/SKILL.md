---
name: tifmrcview-remote
description: Process cryo-EM / cryo-ET data on a remote Linux GPU server with TifMrcView Pro's command-line tool `tmv` over SSH (tomogram reconstruction, membrane / vesicle / microtubule segmentation, single-particle analysis, CTF, denoising), then copy the results back to open in TifMrcView Pro. Use when the user asks to reconstruct, segment, denoise or run SPA/CTF on data on (or to be sent to) a server.
---

# TifMrcView Pro on a remote server (`tmv`)

`tmv` runs TifMrcView Pro's one-click processing without a window. Every
technical choice (alignment, CTF, reconstruction method, denoising,
missing-wedge filling, symmetry, GPU backend…) is made automatically, as in
the desktop app. **Never invent parameters or tuning options**: the only
inputs are the data, what the result is for, and (only when the files do not
say) the pixel size and voltage.

## What users say

Users describe the goal; you do the SSH, copying and commands. Typical requests:
- 「把 ~/data/ts01.mrc 传到 gpu1 上重构断层，做完把结果拿回来」
- 「gpu1 上 /data/tomo/ 里的断层都做一下膜分割，统计囊泡大小」
- 「用 lab-gpu 把 ~/spa/movies/ 这批电影做单颗粒重构，D7 对称」
- "Reconstruct the tilt series in ~/data/ts01 on gpu1 for subtomogram averaging."
- "Check the defocus of the micrographs in /data/session3 on gpu1."

When a user asks how to use this, show them requests like these: they only
name the data, the server and the goal.

## 1. Find out where things are

Ask only for what you cannot see:
- the SSH host (e.g. `gpu1`, `user@10.0.0.5`; `~/.ssh/config` aliases work),
- where the data is (on this computer, or already on the server),
- for tomograms: what the result is for — looking at it / figures (default),
  subtomogram averaging (`--for sta`), or a quick survey (`--for survey`).

Check the server: `ssh HOST 'uname -m; ldd --version | head -1; nvidia-smi -L; df -h ~'`.
Needs Linux x86_64 with glibc 2.34+ (Ubuntu 22.04+, Debian 12+, RHEL/Rocky 9+);
a GPU is strongly recommended (NVIDIA driver is enough, no CUDA
toolkit needed). Check free disk space before copying (a tilt series of
movies can be 20–100 GB); if the home disk is small, put the job folder on a
larger disk you can write to.

## 2. Install or update `tmv` on the server (no root needed)

```sh
ssh HOST 'curl -fsSL https://tifmrcview.com/tifmrcview/cli/install.sh | sh'
ssh HOST '~/.local/bin/tmv info'
```

`tmv info` prints JSON with the GPU found (`"gpu": "CUDA"`, `"Vulkan"`, or
`"CPU"`). With `"CPU"` warn the user that it will be very slow and suggest
installing the NVIDIA driver. Re-running the installer updates `tmv`. If the
server has no internet, download the `.tar.gz` named in
https://tifmrcview.com/tifmrcview/downloads-pro.json (`files.cli`) here,
copy it over and unpack it; the binary is `tmv` at its top level.

## 3. Copy the data to the server (skip if it is already there)

Use `rsync -a --partial --info=progress2` into a fresh folder per dataset,
e.g. `~/tmv-jobs/<name>/`. Copy everything that belongs to the acquisition:
- tilt series: the stack (`.mrc`/`.st`) **and** its `.mdoc` / `.tlt` /
  `.rawtlt` with the same name; or the movies + `.mdoc` + gain reference;
- SPA: the folder of micrographs or movies, plus any gain reference and
  config/`.xml`/`.mdoc` files beside them (they carry pixel size, voltage, dose).

## 4. Run — one command per purpose

Always in the background with a log, because jobs take minutes to hours:

```sh
ssh HOST 'cd ~/tmv-jobs/NAME && nohup ~/.local/bin/tmv COMMAND INPUT [OPTIONS] > tmv.log 2>&1 &'
```

| The user wants | Command |
| --- | --- |
| Not sure / "process this" | `tmv run INPUT` (detects the data type) |
| Tomogram from a tilt series or from movies + mdoc | `tmv tomo ts.mrc` or `tmv tomo ts.mdoc` |
| … for subtomogram averaging | `tmv tomo ts.mrc --for sta` (adds a RELION 5 folder and a clear `"look"` tomogram) |
| … just a quick look | `tmv tomo ts.mrc --for survey` |
| … only some processing steps | `tmv tomo ts.mrc --steps align,n2n,wedge,flat` (any of them; `none` = fast: about 18 Å voxels, 9 Å once align/n2n/wedge is asked for; add `bin1`…`bin16` to choose the binning yourself) |
| … tune one series (an agent trying settings) | `tmv tomo ts.mrc --for sta --patch 5x5:400 --exclude 0,40 --thickness 300 --method sart --iterations 5 …` — see "Tuning a reconstruction" below |
| Average a particle from tomograms (subtomogram averaging) | `tmv sta ts.mrc` or `tmv sta ts_sart3_b2_flip.mrc [more.mrc …]` makes the cards and stops; the user chooses, then `--pick N` (step 5) |
| Membranes, vesicles, microtubules of a tomogram | `tmv membranes tomo.mrc` |
| Single-particle reconstruction | `tmv spa FOLDER` (see step 5) |
| Defocus / CTF of micrographs | `tmv ctf FOLDER` |
| Denoise an image or stack | `tmv denoise FILE` |

Options that exist (use only when needed): `--pixel Å` and `--kv kV` when
the files do not carry them (the error JSON says so; a header pixel size of
0 or exactly 1 counts as not carried, and for tomograms and tilt series
`--pixel` fills in only such files, a pixel size the file states wins), `--symmetry D7` for SPA
when the user knows the point group, `--kind N` for SPA and `--pick N` for
STA (step 5; the user's choice: see the `needsChoice` entry below; `--auto`
lets the program choose, only for unattended batch runs the user asked for),
`--out DIR` for STA (default: `4_sta/` in the project folder; for a
tomogram of an older flat project or from elsewhere, a folder
`<first input's name>_sta` beside it), `--fresh`
to redo instead of reusing finished steps. For SPA movies: a gain reference
beside them (name with gain, CountRef or `norm-`) is found and applied by
itself; otherwise `--gain FILE`. `--dose e/Å²` (total per movie) turns on
dose weighting when no config file gives the dose; with these after a first
run, add `--fresh`. `"movies"."warnings"` in the result says when to.

Membrane segmentation needs the MemBrain-seg model, which users download
themselves from the official page (https://github.com/teamtomo/membrain-seg,
a `.ckpt` file); do not fetch it from anywhere else. Copy it to the server
once and run `tmv setup --membrane ~/models/membrain.ckpt`. After that
`tmv tomo --for display --membranes` also segments membranes (not by
default: it takes longer than the reconstruction itself). SPA gets better
picks with SAM 2.1: `tmv setup --sam` downloads it once (156 MB).

On a server with several GPUs, look at `nvidia-smi` first and run on an idle
card: prefix the command with `CUDA_VISIBLE_DEVICES=N` (tmv then uses CUDA on
that card). Never take a card another job is using fully.

Follow progress: `ssh HOST 'tail -n 5 ~/tmv-jobs/NAME/tmv.log'`. Check every
few minutes, more rarely for long jobs; `pgrep -f "tmv "` tells whether it is
still running. A second tmv job on the same GPU waits for the first to finish
by itself (two at once run out of GPU memory); it says so in its log.


## Tuning a reconstruction

Normally the program chooses every setting itself, judging each choice by
how well a tomogram without some views predicts those views. To try other
settings on one tilt series (not a folder), give them to `tmv tomo`; anything
not given is still chosen as usual:

- `--patch 5x5:400` patch-tracking layout (columns x rows : size in pixels)
- `--axis °` starting tilt-axis angle
- `--exclude 0,1,40` ALL views left out (section numbers from 0); `none` uses every view
- `--ctf-res 30,5` and `--defocus 5000,80000` CTF fit range and defocus search (Å)
- `--bin N`, `--thickness N`, `--z-offset N` (output voxels)
- `--method sart|sirt|wbp`, `--iterations N`, `--lambda x`
- `--n2n-steps N` Noise2Noise training steps

The result's `"settings"` lists every value the run used (given or chosen),
`"tuned"` the ones that were given, `"selection"` the scores of the program's
cross-validated choices, plus `"residual"`, `"thickness"` and `"timings"` (seconds per step, named by the stable step ids listed in `tmv params --json` under `"steps"`: align, ctf, preview, tiles, views, level, reconstruct, n2n, denoise, deconv, wedge, membranes, export), and `"done"` (ids of the optional steps that ran: fine_align, flatten, n2n, wedge, wedge_n2n);
the job record (`tmv jobs --id ID`) keeps the command line. Change one setting
per try and compare. Settings that change the alignment or CTF make them again.

`tmv params tomo` lists every option you may turn (the ones above and more: CTF
astigmatism limit and tile, phase flipping, the held-out search's bar
`--select-sigma`, `--select-candidates`, `--select-bin`, `--select-held`, and the
settings of `--step NAME --req JSON`) with its step, unit, default or how the
program chooses, range and effect; `tmv params tomo --metrics` lists the numbers
each step reports. In MCP: `tmv_params` (`command`, `metrics`). Each step also
leaves one plain sentence (`steps[].summary` in the job record, `"summaries"` in
the result; printed on stderr as the step ends) and its numbers
(`steps[].metrics`, `"stepMetrics"` in the result: alignment residuals per view,
the candidates of the held-out search with gain and error, CTF per view,
reconstruction size and voxel, …). `tmv look TOMOGRAM --axis xz --montage 6`
draws side views; its JSON's `"toVoxel"` and `"coordinates"` say how a point of
the picture maps to voxels and to the stack, the raw and the look tomogram.

## 5. Read the result

When the job ends, the log ends with one JSON object, also saved beside the
input as `INPUT.tmv.json` (`tmv.json` inside a folder; `tmv tomo --for sta`
and `--for survey` save `INPUT.sta.tmv.json` and `INPUT.survey.tmv.json`, so
one stack's results do not overwrite each other; `tmv sta` saves
`OUT/sta.tmv.json`, so the `.tmv.json` of a tilt series from `tmv tomo` stays):
- `"ok": true` — `"open"` is the file to look at; other fields hold the
  numbers to report (resolution, defocus, vesicle count…); `"note"`, when
  present, is something the user should know (translate it if needed).
- `"ok": false` — `"error"` (often Chinese, translate it) and maybe `"hint"`
  say what is missing; fix it (e.g. add `--pixel`) and run again. Finished
  steps are reused.
- `"needsChoice": true` (exit status 2, SPA only) — several kinds of
  particle were found. Copy the `png` strips of `"kinds"` here (quote a
  remote wildcard so the local shell leaves it alone:
  `rsync -a 'HOST:~/tmv-jobs/NAME/tifmrcview-spa/kind*.png' .`) and **show
  them to the user** (or look at them yourself if the user asked you to
  decide): pick the protein, never ice, carbon edges or clumps; different
  views of the same particle can be picked together. Then run
  `tmv spa FOLDER --kind N` (or `--kind 1,3`).
- `"needsChoice": true` (exit status 2, STA) — plain `tmv sta` made class-average
  "cards" of the blobs in the tomograms (`"cards"`: `id`, `diameterA`,
  `members`, `compact`, `likely`, `path`; the files are `card_N.mrc` in
  `"cardsDir"`) and **stopped on purpose**: what to average is the user's
  choice, never yours, and nothing has been averaged. Copy the cards here,
  **show them to the user** (in TifMrcView Pro, best on the clear `look`
  tomogram, where they can also mark particles, lines, surfaces or spheres and
  save `marks.json`) and **ask which one**; do not guess, and do not pick the
  card that "looks best" for them. `likely` and `compact` and the hints on
  stderr (likely a particle, line-like or layer-like) only describe the card's
  shape. Then run the command in `"next"` (`tmv sta --pick N TOMOGRAM…`) with
  the card the user chose, or `tmv sta --points marks.json …` for what they
  marked. It names the tomograms, so a tilt series is not reconstructed again.
  The cards are kept in `OUT/cards/` (delete it to make them again). Only when
  the user explicitly asked for an unattended batch run, add `--auto`: then
  `tmv sta` tries each card as a template (`"trials"`: per card `ok`, `reason`,
  `particles`, `agreement`, `fsc`) and takes the strongest itself (it names the
  others on stderr); it stops with this status only when no card gave an average,
  and then the same rule holds: show the cards (`"ok": true` and a high
  `"agreement"` in `"trials"` are hints) and ask which one.

`tmv tomo --for sta` also makes a clear companion of the tomogram (twice the
voxel size, denoised and deconvolved) to look at and pick particles on, and
prints it as `"look"`: its `path`, and `scale` and `offset` with which a voxel
of the full-detail tomogram is `scale` × the voxel of the look tomogram +
`offset` (per axis x, y, z). Anything that becomes a card or an average comes from the full-detail tomogram.
`tmv sta` makes the cards from the full-detail tomogram only (the look one
loses the internal structure that classes and averages need), searches the
look tomogram for particles with the card as template, and cuts, aligns and
averages the full-detail one (`"look"` per tomogram in its output;
`particles.csv` stays in full-detail voxels); it finds the look record in the
`*.tomo.json` (in `2_tomograms/`, or beside the tomogram of an older flat
project), and goes on without it, with a line on
stderr, if the file is missing.

`tmv sta` takes tilt series (their tomogram is made first, exactly as
`tmv tomo --for sta` does) or tomograms that `tmv tomo --for sta` wrote, one
or several of the same specimen. Without `--pick`, `--points`, `--template` or `--auto` it
only writes the cards to `OUT/cards/` and stops (exit status 2): the user
chooses what to average, then you rerun with `--pick N` or `--points
marks.json`, and everything after the choice is automatic. When what the user wants is not a small particle (anything at all: a large complex, a bud, a junction), ask them for two or three examples and pass them as circles: `--marks marks.json` with marks of kind `"example"` (`{"marks":[{"kind":"example","tomogram":"/abs/tomogram.mrc","points":[[cx,cy,z],[rx,ry,z]]}]}`: the centre and any point on the circle, voxels of that file); everything that looks like them is found in all the inputs, at each of the sizes circled, and averaged into `OUT/circled/` (the places found are in `OUT/circled/found.json`). `--template map.mrc` (or `.em`) uses a density map the user already has as the template and runs to the end without stopping (result in `OUT/own/`). `--start-map map.mrc` (with circles, also with `--only`) starts the alignment from that map instead of the places' own average, when the user has a starting reference (a published map, low-passed by the rounds). `--kinds` (with the same tomograms and `--out`, on a finished average) sorts its particles into kinds and lists them (JSON `kinds`: `id`, `count`, `share`, `map`; an empty list means one kind, say so plainly); `--kinds --keep 1,3` then averages only those kinds at their poses into `OUT/…/kinds/kept/` and prints the usual summary (`kept` in the JSON); the user chooses which kinds to keep. With `--auto` it
tries every card (at most 12) as the template of a coarse run (`OUT/trials/`, the
results kept in `OUT/cards/trials.json`; a card that is a layer, a line or a
small blob finds no group of particles that stands out, a particle gives an
average whose two halves agree far out: its `"agreement"` is the area under
their FSC, 1/Å), then, by itself when the cards within 0.75 of the best agreement show one kind of particle
(it takes the best of them and says on stderr which cards show the same
particle; with `--pick N` it skips the trials), the average of everything that looks like card N: `average.mrc`, `average_raw.mrc`, `half1.mrc`,
`half2.mrc`, `particles.csv` and `sta.json` in `OUT/` (`"open"` is
`average.mrc`, weighted by the half agreement, sharpened (`"sharpenB"`, Å², negative; absent when no fit was possible) and cut at the resolution; `average_raw.mrc` is the plain average; `"particles"` how many were averaged). Where the tilt series is known the average is made from the tilt images themselves when that makes the halves agree better than the tomograms do, and the image shift of each view, shared by all the particles of its tomogram, is refined from them and kept only if the halves then agree better by more than 1% (`"viewsRefined"` in `sta.json`, `true` when kept). The JSON also has
`"trials"` (when the cards were tried), `"resolutionA"` (FSC 0.143 between the halves) with the curve `"fsc"`,
`"diameterA"` with `"diameterFrom": "card"` (1.33 × the card's size),
`"candidates"`, `"seconds"` (the whole run, a tomogram made first included),
`"searched"` (`"look"` or `"raw"`: which tomogram the template was searched
on) with `"searchVoxelA"`, and `"viewsRefined"` (present when the views were refined; `true` when that was kept), and `"ctfLimited": true` when the FSC has a dip
that rises again (a local minimum below 0.5 followed by a value 0.15 higher):
the halves disagree at a zero of the contrast transfer and agree again behind
it. `"resolutionA"` is then the dip and `"signalA"` is where they last agree
(finer; the data holds that much); both are steady from run to run. (`"kinds"` and `"distinct"`
are left out; they belong to the blob search.) Progress on stderr counts the
steps of the whole run ("Step k/N · …"); a line per trial says what each card gave,
and one says which card was taken and where the others are when `--auto` picks a card itself, and the last
line gives the resolution, the particle count and where `average.mrc` is.
The tilt range comes
from the `*.tomo.json` of each tomogram (`2_tomograms/`, or beside it in an
older flat project); without one it assumes -60 to 60
and warns on stderr. Do not quote a resolution unless the user asks: report
the particle count and let them judge the average and the two halves.

### Job records

Each run of `tmv tomo/sta/spa/ctf/denoise/membranes/labels/run` also keeps
a job record on the machine it ran on (command line, version, host, progress,
seconds per step, result and output files): `tmv jobs` lists them,
`tmv jobs --id ID [--wait S]` shows one, `tmv jobs --id ID --cancel` stops
it. Report results with their job id so they can be traced and run again.
Through MCP (`ssh server tmv mcp` or the local app's `tmv mcp`), `tmv_run`
starts a job in the background and `tmv_job` follows it.

## 6. Copy the results back and open them

Copy back the files named in the JSON, or the whole job folder without the
raw movies (`*.eer`, `*.tif(f)`, `*.frames.tif`, `*.mrcs`) and the motion-corrected
micrographs, e.g. (label maps
`*.labels.tif` are kept):

```sh
rsync -a --info=progress2 --include '*.labels.tif' --exclude '*.eer' --exclude '*.tif' --exclude '*.tiff' --exclude '*.mrcs' --exclude 'motion/' HOST:tmv-jobs/NAME/ ./NAME/
```

Then tell the user what to open in **TifMrcView Pro**:
- tomogram: the `"open"` file; its label map (`*.labels.tif`, materials
  膜 membrane / 囊泡 vesicle / 微管 microtubule) opens with it, and the 3D view
  shows them; vesicle sizes are in `*.vesicles.csv`;
- STA: `average.mrc` (weighted by the half agreement, sharpened, cut at the resolution; `average_raw.mrc` is the plain one; and the half maps `half1.mrc`, `half2.mrc`); the
  picked particles are listed in `particles.csv`;
- SPA: the sharpened map (`"map"`) in the 3D view; opening the folder in the
  SPA workspace shows every step (project files move with the folder);
- the cryo-ET workspace likewise reopens the dataset (`*.tomo.json`, in
  `2_tomograms/` of the project folder).

Where a cryo-ET job's files go: the folder that holds the raw tilt series
(or the movie frames and the `.mdoc`) is the project folder, and each step
gets a subfolder in it; the raw files are never moved or changed. `1_motion/`
motion-corrected tilt series made from movie frames (and their even/odd halves);
`2_tomograms/` the dataset `<stem>.tomo.json` and the reconstructed tomograms
(and halves); `3_clean/` what is made from a tomogram to look at (the `look`
tomogram, denoised, deconvolved, missing-wedge-corrected files); `4_sta/`
subtomogram averaging (`cards/`, `average.mrc`, …, and the RELION 5 folder).
A label map stays beside the image it labels (`*.labels.tif`), so the
membranes of a clean tomogram lie in `3_clean/`. A project made by an older
version has everything flat beside the tilt series (its `<stem>.tomo.json`
lies beside the stack); it stays flat and keeps working.


Report briefly: what ran, how long, the key numbers from the JSON, and the
paths. Remove large intermediate files on the server only if the user agrees.
