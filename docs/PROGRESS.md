# VBall progress log

The living record of what has been built, the decisions behind it, how it was verified, and
what comes next. Read this first when picking the project up. Design rationale lives in
[ARCHITECTURE.md](../ARCHITECTURE.md); the original milestone plan in
[IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md).

## Scope (set 2026-11-23)

- **One user** (the owner). No multi-tenant scaling, billing tiers or per-user rate limiting.
  Authorization still checks ownership on every resource, because it's cheap and prevents bugs.
- **Free tiers only**: Vercel Hobby, Supabase Free, Cloudflare R2 (10 GB free), Modal Starter
  ($30/month credit). Storage is capped below the R2 free tier in the app itself.
- **Priority**: quickly cutting dead time out of match videos (rally detection + highlights),
  polished on a phone. Stats and player/ball/action ML are later and optional.

## Status

| Milestone | State | Notes |
|---|---|---|
| M0 Repo, tooling, local stack, CI | Done | |
| M1 Database schema + migrations | Done | |
| M2 Sign-in (Supabase) | Done, deployed | Invite-only; password sign-in |
| M3 Direct uploads to object storage | Done, deployed | Backblaze B2 in production |
| M4 Job system + ingest worker | Done, deployed | Modal CPU worker |
| M5 Heuristic rally detection in worker | Done, deployed | Learned model in production; heuristic is the fallback |
| M6 Review/correction web UI | Built, then removed from the video page | Owner: the model does the cutting; labels come from reference cuts |
| M7 Server-side highlights | Done, deployed | Export all/starred rallies as one MP4 |
| M8 Deployment (Vercel, Supabase, B2, Modal) | Deployed 2026-11-28 | web https://vball-ai-jtsd.vercel.app, API https://vball-ai.vercel.app, processing on Modal (GPU); docs/DEPLOY.md |
| M9 Labels + datasets | Done (changed) | No hand labelling: Balltime cuts are the labels ("Attach reference cut" on the video page, aligned in the cloud) |
| M10 Benchmark harness | Done | F1@0.5 vs Balltime on held-out matches/gyms; ml/experiments logs |
| M11 Feature extraction at scale | Done, deployed | DINOv2 + audio features on the Modal GPU, saved per video for retraining |
| M12 Train rally model | Done, improving | Production 2026-12-01.922c: 0.909 F1 on the Harry Xu test match (was 0.886); target 0.95 |
| M13 Integrate, gate, promote | Done, deployed | Model registry; retrains in the cloud when a reference cut is attached, goes live only if not worse |
| M14 Court keypoints + homography | Replaced for now | Court area learned per video from rally times (ball) and a net line fitted per rally (players); no keypoint model |
| M15 Players: detection, tracking, sides | Done, deployed | RF-DETR Small + ByteTrack, our (near) side only, bystanders dropped, swapped tracks split |
| M16 Ball tracking | Done, improving | Self-trained detector (round 1) live since 2026-12-01: ball shown 72-82% of rally time on held-out gyms vs 43-66%; fixtures and brief jumps filtered |
| M17 Overlays, serve side, point winner, sets | Partly | Ball + player overlays in the player are done; serve side / point winner / sets not started |
| M18 Touch (contact) detection | Done, improving | Gravity arcs + learned scoring; held-out F1 0.73-0.87 vs Balltime |
| M19 Action types (serve, pass, set, attack, block, dig) | First version live | Logistic regression + rally grammar; held-out 48-84% |
| M20 Who's who | Done for one video | Name grid (pick photos, look-alikes refill) live; remembering names across matches is next |
| M21 Stats engine + stats page | First version (2026-12-18) | Per-team counts from touches + serve direction + possession; rough per-player counts; every number links to its moments. Not checked against data yet |
| M22 Player highlights (+ fixes) | Not started | "All of Martin's touches" reels; quick fixes only where needed |
| Phase 5 Hardening | Partly | fp16 batching done; next: faster ball tracking (~20 min per match), cost tracking, backups |

## Log

### M0 — Foundation (2026-11-23)
- uv workspace (`packages/vball_core`, `services/api`), pnpm workspace (`apps/web`, Next.js 16).
- Docker Compose dev stack: Postgres 17, SeaweedFS as local S3 (MinIO stopped publishing
  images), migrations, API. `docker compose -f infra/docker/compose.yaml --env-file .env up -d --build`.
- CI (GitHub Actions): ruff, mypy --strict, pytest against Postgres, web lint/typecheck/build,
  OpenAPI→TypeScript client drift check, API image build, gitleaks.
- Verified: CI green; `/healthz` and `/readyz` respond from the compose stack.

### M1 — Database schema (2026-11-23)
- Migration `0001`: profiles, videos, uploads, processing_jobs, job_stage_metrics,
  model_versions, analysis_runs, camera_segments, rallies, rally_edits, highlight_exports.
- Invariants enforced in Postgres (CHECK + EXCLUDE): job state/lease consistency, no
  overlapping rallies within a run, one active analysis run per video, one production model per
  task. Row-level security on, deny-by-default (browser never queries Postgres).
- Lesson: `CHECK (a > 0 AND b > 0)` passes when a column is NULL; use `num_nulls`/`coalesce`.
  Tests caught this.

### M2 — Sign-in (2026-11-23)
- Supabase project `hkfzpbzivnnwspckzjbi` (free, us-east-2). Email magic link; Google optional
  behind `NEXT_PUBLIC_AUTH_GOOGLE_ENABLED`. Redirect URLs: localhost:3000 and :3100 callbacks.
- API verifies access tokens locally against the project JWKS (ES256). HS256/`none` rejected,
  key rotation handled, JWKS outage → 503. Profile row created on first request.
- Web: `@supabase/ssr`, `src/proxy.ts` refreshes the session and guards `/account`.
  Next 16 notes: `middleware` is now `proxy`; with Cache Components, session reads must sit in
  `<Suspense>` and call `await connection()` first (Supabase checks token expiry with `Date.now()`).
- Verified: real sign-in by the owner; API returned the profile; forged token against the real
  project rejected.

### M3 — Direct uploads (2026-11-24)
- Browser uploads straight to object storage with presigned multipart URLs; the API never
  touches video bytes. 16 MiB parts (larger for huge files, max 10,000 parts), 3 in parallel,
  5 attempts per part with backoff, URLs re-signed after 45 min, concurrent workers share one
  signing request. Engine: `apps/web/src/lib/upload/engine.ts` (pure, unit-tested).
- Resume: an "unfinished upload" marker (file name+size+mtime → video id) in localStorage. After
  a reload the user re-picks the same file; the engine asks the API which parts storage already
  has and uploads only the rest. Screen wake lock held during uploads on phones.
- API (`services/api/src/vball_api/routers/videos.py`): `POST /videos/uploads`,
  `GET /videos/{id}/upload`, `POST /videos/{id}/upload/parts`, `POST /videos/{id}/upload/complete`
  (server lists parts itself and checks every part + total size before completing; idempotent),
  `GET /videos`, `GET /videos/{id}`, `GET /videos/{id}/playback`, `DELETE /videos/{id}`.
- Free-tier guard: total stored bytes capped at 9 GiB (`VBALL_STORAGE_CAP_BYTES`; R2 free is
  10 GB). Migration `0002` sets the default profile quota to 9 GiB. Only .mp4/.m4v/.mov accepted
  (real content check by ffprobe in M4). Max single file 20 GiB.
- Production bucket setup script: `infra/r2/configure_bucket.py ORIGIN...` (CORS for the app
  origins + abort unfinished multipart uploads after 7 days).
- Verified: 101 Python tests (upload flow against real SeaweedFS: resume, missing parts, size
  mismatch, validation, cross-user 404s, delete), 7 Vitest tests for the engine, and a real
  40 MB 3-part upload + delete in the browser while signed in.

### M4 — Job system + ingest worker (2026-11-24 → 25)
- Queue: `packages/vball_core/src/vball_core/jobs.py` (Postgres, SKIP LOCKED claims, 5-min
  leases + heartbeats, retries with backoff, sweep for crashed workers, cancel). 12 tests incl.
  8 threads racing for 30 jobs.
- Worker: `services/worker/src/vball_worker/` — `media.py` (ffprobe validation, proxy
  transcode, poster), `ingest.py`, `context.py` (progress, cancellation, per-stage metrics in
  `job_stage_metrics`), `runner.py` (loop, error classification, video status reconcile).
  Runs as `python -m vball_worker` (Docker `worker` service) or `Worker.run_until_idle()`.
- Ingest: download original → sha256 → ffprobe (non-video / no duration / > 4 h → failed,
  not retried, friendly message) → proxy: short side ≤720 px (portrait stays portrait),
  H.264 CRF 26 veryfast, ≤60 fps, keyframe every 2 s, AAC 96k, faststart, metadata stripped
  (GPS), iPhone HDR (HLG/PQ) tone-mapped to SDR → poster JPEG → upload → mark ready
  atomically with job success → delete original (`VBALL_KEEP_ORIGINALS=true` to keep).
- API: upload completion enqueues ingest in the same transaction; videos carry
  `processing` (latest job: state, stage, progress, error), `poster_url`, `original_available`;
  `POST /videos/{id}/retry` for failed videos; delete cancels running jobs; storage usage counts
  proxies. Pipeline versions in `vball_core/pipelines.py`.
- Web: library polls every 4 s while anything is processing and shows stage + %; poster
  thumbnails; Retry button; `/videos/[id]` plays the proxy.
- Verified: 137 Python tests (21 worker tests with real ffmpeg + S3 + Postgres: rotated and HDR
  clips, junk file, missing original → retries then fails, cancel mid-run), CI installs ffmpeg
  and checks the worker image has zscale/tonemap. Docker worker processed a 20 s 1080p clip
  queued for the owner: ready in 2.3 s, proxy 2.5 MB, original deleted.
- Not yet measured: a real match. Synthetic test patterns compress unrealistically well, so
  don't use the 2.5 MB/20 s figure for storage planning.

### M5 — Rally detection (in progress, 2026-11-25)
Done:
- `services/worker/src/vball_worker/rally/heuristic.py`: Python port of the original
  `detect.js` ("heuristic-v1", hand-written rules, not ML). Parity test runs the original JS
  (`reference/rally-cutter-js/`) under Node on 60 synthetic matches x 3 sensitivities and requires
  identical output; 4 of 6 deliberate mutations are caught (the 2 survivors are `>=` vs `>`
  boundary tweaks that float timestamps never hit exactly).
- `rally/features.py`: deterministic motion (play-area polygon mask, 256x144 @ 5 fps), whistle
  band audio, camera-move detection.
- Sample match (owner's 21-min 1080p60 set, kept outside the repo): proxy 6.3 min on the dev
  laptop, 178 MB (~0.5 GB/h); features 60 s; 55 whistles, 57 rallies, 9.8 of 21.1 min kept;
  3 camera moves detected. 12-frame spot check looked right; accuracy NOT measured (no labels).

Also done (part 2):
- Migration `0004`: `videos.play_area` (normalised polygon, 3-16 points).
- Worker `analyze.py` (job kind `analyze`, pipeline `rally-heuristic-1`), enqueued automatically
  when ingest succeeds. Writes features artifact, analysis_run (made active atomically),
  camera_segments, rallies (`confidence` NULL: heuristic scores aren't probabilities).
- API: `GET /videos/{id}/rallies`, `PUT /videos/{id}/play-area` (re-runs detection),
  `POST /videos/{id}/analyze {sensitivity -5..5}`.
- Review screen `/videos/[id]` in the owner's requested layout (video left, rally panel right
  with Rallies / Longest / Starred tabs, "m:ss – m:ss | Rally #n" rows, current rally
  highlighted, star), "Skip dead time" playback, Fewer/More sensitivity. Stars are per-browser
  (localStorage) until M6. Actions/scoreboard/stats intentionally absent (no model yet).
- Bug caught by tests: JSONB `None` was stored as JSON `null`, violating a CHECK; JSONB columns
  that may be NULL now use `none_as_null=True`.

### M6 — Corrections → training labels (in progress, 2026-11-25)
- Owner direction (2026-11-25): no hand-tuning; learned ML/CV that improves itself through
  gated retraining (promote only if better on unseen matches). See ARCHITECTURE §8.
- Heuristic on the sample match is poor on short rallies: late ends (motion never settles
  after points), missed serves, false rallies. Owner's Balltime rally list for the same video turned
  out to use a condensed timeline (2-3 s between rallies, ends at 10:55 of a 21:03 video), so it
  can't be compared position-by-position (an earlier "3 missed" comparison was wrong). Totals:
  Balltime 47 rallies / 9.0 min / median 10 s; ours 48 / 8.7 min / median 10 s. Owner-observed
  boundary errors still stand. Balltime output is a reference only, never training data.
- `vball_core/rallies.py`: effective rallies = predictions + append-only edits (add / modify /
  delete); user-added rallies survive re-analysis. API: `POST /videos/{id}/rallies/edits`
  (no overlaps, 404 for others' videos), `POST /videos/{id}/review` freezes the corrected list
  into `rally_label_sets` (migration 0005) with the model's original bounds kept.
- Next: editing UI (drag edges, set start/end to playhead, add, delete, mark reviewed,
  play-area editor) → owner labels this match → dataset builder + eval harness → learned
  rally model (frozen video embeddings + temporal model) → gated auto-retraining.

### Reference labels from Balltime (2026-11-25)
- Owner's choice (personal project): use Balltime's rally cutting for the sample match as the
  reference. Balltime only exports its condensed rally video (10:58); `ml/eval/align_reference_cut.py`
  aligns that cut to the original by frame fingerprints: all 47 rallies matched in order
  (similarity 0.98-1.00), about +/-1 s (list times are whole seconds).
- Stored as a `rally_label_sets` row (source `reference:balltime`) and shown as the match's
  active rally list (pipeline `reference-import-1`). Not hand-verified by the owner.
- **Baseline, heuristic-v1 vs this reference:** F1 0.40 at tIoU>=0.5 (19/47), 0.21 at >=0.7;
  median start error 0.8 s, end error 4.1 s (ends late). This is the bar the learned model must beat.
- Next: learned rally model (frozen pretrained frame embeddings + audio -> temporal model),
  trained/evaluated with held-out time blocks of this match until more matches exist.

### Learned rally model, first result (2026-11-25)
- `ml/` package (CPU PyTorch, Transformers): `features.py` (frozen DINOv2-small CLS embedding of
  the play-area crop at 5 fps + 32 log audio bands), `rally_model.py` (dilated temporal CNN,
  ~6 s context each side, per-step P(rally); generic decoding: smooth, 0.5 threshold, join gaps
  <1 s, drop <2 s), `evaluate.py` (Hungarian tIoU F1, boundary errors), `crossval.py`.
- Sample match, 4-fold blocked CV with 10 s guard bands, 3 seeds, vs the aligned Balltime
  reference: **learned F1@0.5 0.99, F1@0.7 0.97, median start err 0.2 s, end err 0.4 s**;
  heuristic-v1 F1@0.5 0.40 / 0.21. Per-fold learned 0.97-1.00, heuristic 0.28-0.52.
- Caveats: one match, one gym, one camera; the reference is Balltime (~+/-1 s), not
  hand-verified. Within-match CV can't show generalisation to other venues.
- Cost: feature extraction 12 min CPU for 21 min of video on the dev laptop (GPU later).
- Wired in (2026-11-25): `python -m vball_ml.train_rally MANIFEST OUT.pt --version V --metrics M
  --register` trains an ensemble on all labelled matches, uploads it to
  `models/rally/<V>/model.pt` and makes it the production rally model (previous -> retired),
  recording held-out metrics. The worker's analyze job uses the production model
  (`rally-learned-1`, detector `learned:<V>`, confidence = mean model probability, uncalibrated),
  verifies the artifact's sha256, caches it in-process, and falls back to heuristic-v1 with a
  recorded `fallback_reason` if there's no model or it fails. `ml` no longer imports the worker
  (worker -> ml dependency). Worker image now includes CPU PyTorch (~4.3 GB image; slim later).
- Production model `2026-11-25.1`: 3-seed ensemble trained on the sample match (registered in
  the local stack only; the cloud registry starts empty at deployment).
- Promotion gate today is manual (beats heuristic in held-out CV). Automated retrain + gate
  (only promote if better on unseen matches) comes once there is more than one labelled match.

### M6 — Editing screen (2026-11-25)
- `apps/web/src/app/videos/[id]/edit-tools.tsx`: for the selected rally, Start/End <- current
  time, +/-0.5 s nudges, delete (confirm); add a rally around the current time; Mark reviewed
  (saves a label set); shows when last reviewed. `play-area-editor.tsx`: draggable polygon over
  the paused video (letterbox-aware), Save & re-detect / Cancel / Reset.
- Verified in the browser while signed in: nudged rally #1's end and restored it (edits
  recorded, effective rally back to 6.8-14.2 s), play-area editor showed the saved polygon
  aligned with the court; cancelling queued no job. The learned model's rally #1 (0:07-0:14)
  matches Balltime's ace rally.

### M7 — Highlight export (2026-11-26)
- API (`routers/highlights.py`): `POST /videos/{id}/highlights {rally_ids, padding_s, name}`
  freezes clip times (effective rallies, padded 0.5 s, merged when they touch),
  `GET /videos/{id}/highlights` (status, progress, presigned download with a friendly file
  name), `DELETE /highlights/{id}`. Exports expire after 30 days and count toward the storage cap.
- Worker (`highlight.py`, job kind `highlight`): cuts each clip from the 720p proxy with
  input seeking + re-encode (frame-accurate, CRF 22), joins with the concat demuxer, uploads,
  marks ready atomically; a job that fails for good marks the export failed.
- Web: "Highlight videos" panel on the match page (export all / starred, progress, download, delete).
- Verified: tests (cut + join duration = sum of clips, failure path); real export of the
  sample match: 47 clips, 9.9 min, 112 MB, cut 165 s + join 2 s on the dev laptop.
- Sign-in: Supabase's built-in mailer hit its hourly limit after repeated re-logins. Added
  password sign-in (toggle on /login) and "Set a password" on /account.

### Generalisation work (2026-11-26)
**State when handed off:** all code committed; the gated retrain (`2026-11-26.1`) was stopped
before it registered anything, so local production is still `2026-11-25.1` (trained on TFC only).

Second reference match: HJSC "Team Adam vs Big Chillin G2 S1" (16:13, different gym, no play
area marked). Balltime list read from their rally panel, cut aligned (45 rallies, all in order,
match >= 0.975). Reference files now live in `ml/references/` (`*.balltime.json` = rallies in
original-video seconds; `*_cut_times.txt` = Balltime's condensed-timeline list).
Source videos are NOT in git (owner's Downloads folder on the work laptop):
`Nov 15, 2026 TFC Asians Tourney ... [EiwsJWsGqwA].mp4` (+ ` (1).mp4` Balltime cut) and
`Oct 29, 2026 Team Adam vs Big Chillin at HJSC ... [3LDBrZ2Peeo].mp4` (+ ` balltime].mp4`).

Results (F1@tIoU0.5 vs Balltime, each test gym unseen in training):
| Recipe | TFC->HJSC | HJSC->TFC |
|---|---|---|
| production 2026-11-25.1 (TFC only) on HJSC | 0.00 (0 predicted; probs ~0) | — |
| global feature normalisation | 0.00 | 0.14 |
| **per-video feature normalisation** (adopted in code) | **0.59** (start/end err 1.0/1.2 s) | **0.73** (1.0/1.0 s) |

Code added: `ml/src/vball_ml/matches.py` (`score` / `import` / `retrain` with leave-one-match-
out and a promotion gate; production model records `trained_on`), `video_norm()` in
`rally_model.py` (bundles with `meta.input_norm == "per_video"` apply it at predict time), worker
saves `learned_features.npz` per analysis (`params.learned_features_key`) so retraining doesn't
re-extract.

**Owner's goal: ~95% F1 vs Balltime on unseen gyms.** Planned next experiments (score every one
leave-one-gym-out; log results here; avoid brute-force tuning on just two videos):
1. Consistent input: TFC features used a play-area crop, HJSC full frame. Re-extract TFC full
   frame (or always full frame) and compare.
2. Motion cues: add embedding differences (x_t - x_{t-1}) / short-window std.
3. Augmentation: feature noise, random temporal scaling, audio gain jitter.
4. Decoding robust to calibration shift: per-video adaptive threshold (e.g. quantile/Otsu)
   vs fixed 0.5 — generic, not fitted per video.
5. Capacity/regularisation: width, dropout, epochs.
Then run `python -m vball_ml.matches retrain --version <v>` (needs the local stack + both
videos' features in storage) and rebuild the worker. A third match from another gym is needed
to confirm any score near 95% isn't selection luck.

New-PC notes: local Docker data (database, storage, models, features) does NOT transfer. To
continue experiments on another PC: copy the 4 match videos, start the stack, re-ingest, and
features are recomputed (~15 min/match on CPU), or just continue other milestones (M8 deploy).

### Three-match model + honest agreement in the UI (2026-11-27)
Why HJSC showed no rallies: production was still `2026-11-25.1` (TFC only, global
normalisation), which predicts ~0 everywhere at HJSC. Fixed by shipping the cross-gym recipe.

- Third reference match (TFC "Dino vs Carlos Santos" T2 G1 S1, 46 rallies aligned) imported.
- `python -m vball_ml.train_production --version V --trained-on ID,ID,ID --register` trains the
  best recipe (motion cues, per-video norm, width 128, dropout 0.5, min gap 3 s) on all
  reference matches. The model file carries its recipe (`Bundle.prepare` / `decode_params`), so
  the worker runs it exactly as evaluated. Production is now **`2026-11-27.1`** (tfc, hjsc,
  tfc2); `2026-11-25.1` retired. All three videos re-analysed (47 / 45 / 46 rallies).
- Worker re-uses a previous run's `learned_features.npz` when extractor and play area match, so
  re-detecting with a new model takes seconds.
- Held-out results, 3 matches (F1@tIoU0.5 vs Balltime):

| Test | TFC Finals | HJSC | TFC Dino/Carlos | mean |
|---|---|---|---|---|
| leave-one-match-out | 0.96 | 0.81 | 1.00 | 0.921 |
| **leave-one-gym-out** | 0.91 | 0.81 | 0.94 | **0.884** |

- UI: each video page shows an "Agreement with Balltime" card (core `compare_to_reference`,
  API `RalliesOut.reference`), per-rally "not in Balltime" tags and missed-rally buttons. When the
  active model was trained on that video, the card leads with the held-out score
  (`metrics.held_out_by_video`, leave-one-gym-out preferred) and shows the in-sample agreement
  only as a footnote, so improvements seen in the UI are honest.
- Next levers toward 95% on unseen gyms: more matches from other gyms (biggest), a pretrained
  ball tracker (TrackNetV3, MIT) and/or player detector as extra features, judged
  leave-one-gym-out. HJSC's weakness is rally ends (median end error 1.4 s) and a few short
  rallies missed.
- Local stack: always start compose with `--env-file .env` (without it the API exits on an
  empty `supabase_url`).

### Fourth match, unseen-match test, M8 groundwork (2026-11-27/28)
**Reference labels without Balltime's rally list.** `ml/eval/segment_reference_cut.py ORIGINAL
CUT OUT.json` matches every 2 s of a Balltime cut to the original (fingerprints) and splits where
the time offset jumps. Balltime's export pads each rally (-0.4 s start, +2.8 s end vs its list):
measured on HJSC G2S1 (45/45), confirmed on TFC Dino/Carlos without retuning (46/46, F1 1.000,
median 0.2/0.6 s). So the owner only needs to send the original + Balltime's cut.

**Data:** 4th training match HJSC "Adam vs Big Chillin G2 S2" (50 rallies;
`data/features/hjsc2.full.npz`, made with the app's 720p proxy settings; not in the app).
Test-only match TFC "Dino vs Harry Xu Seeding G2 S2" (45 rallies, app video e3fd973f…), never
used for training. `vball_worker.dev_upload PATH` adds a local file to the app like a browser
upload.

| Model | Harry Xu (unseen) F1@0.5 vs Balltime |
|---|---|
| 2026-11-27.1 (3 matches) | 0.841 (43 rallies; offline score = app, so results are reproducible) |
| **2026-11-27.2 (4 matches, now production locally)** | **0.870** (47 rallies, 40/45 found) |

4-match leave-one-gym-out: mean 0.841 (tfc 0.93, hjsc 0.81, tfc2 0.96, hjsc2 0.67). Main error
on Harry Xu: back-to-back rallies merged (quick next serve). Next ML step: fix that
(between-rally gaps), judged leave-one-gym-out and on Harry Xu; more gyms remain the biggest
lever. Promotion rule used: train with `train_production --out`, score the unseen test match
offline, `matches publish` only if better.

**M8 deployed (2026-11-28):** web https://vball-ai-jtsd.vercel.app (Vercel project
`vball-ai-jtsd`, root apps/web), API https://vball-ai.vercel.app (Vercel project `vball-ai`, root
deploy/api; /readyz checks database + storage), Supabase DB migrated to 0005, B2 bucket
`vball-mz-2026` (us-east-005, CORS for the web URL; lifecycle must be "keep only the last
version"), GitHub Actions secrets set, rally model 2026-11-27.2 published to production.
Owner's settings live in git-ignored infra/production.env. Verified: API health/readiness,
CORS from the web origin, worker run connects to the DB and exits idle. Fixed on the way: worker
steps were skipped on dispatched runs ('' == '0' in Actions expressions).

**M8 (deploy) groundwork:** Modal ruled out (without a card it gives $1/month, not $30). Plan:
web + API on Vercel (`apps/web`, `deploy/api`), Supabase DB, Backblaze B2 storage, video
processing on GitHub Actions (`.github/workflows/worker.yml`, started by the API via
`repository_dispatch` + half-hourly safety net; `python -m vball_worker --until-idle`).
Worker runs on CPU (~15–20 min/match). Owner steps: docs/DEPLOY.md. The Vercel entry
(`deploy/api/api/index.py`) runs FastAPI startup on the first request if the runtime skips
lifespan (tested locally with lifespan off). Speed ideas for later: decode once for proxy +
embeddings; GPU if a free no-card option appears.

### Cloud run-through, parallel analysis, B2 download cap (2026-11-28)
**Working in the cloud:** phone upload → API → GitHub Worker (repository_dispatch) → ingest
6.1 min + analysis 9.8 min for a 19-min set on one 4-core runner → 45 rallies (model
2026-11-27.2). Manual rally editor removed from the video page (owner: the model does the
cutting).

**Parallel analysis (built, not yet measured):** `vball_worker.shards` + `.github/workflows/
embed.yml`; worker.yml sets `VBALL_EMBED_SHARDS=4` (worker embeds slice 1, 3 helper runners the
rest, missing slices redone locally). Slices join bit-for-bit (900/900 rows). First cloud test
failed (worker lacked `httpx`, fell back to heuristic; fixed), second was blocked by the B2 cap.
**Next session: check the second upload (video 3332a3c3…), queued for after the reset; its
analysis is the first real sharded run.** Read its Worker + Embed slice logs (`embed_sharded`,
`embed_joined` events) and compare with 9.8 min.

**Backblaze free tier = 1 GB/day downloads** (resets 00:00 GMT): one match costs ~0.7 GB
(original 533 MB to ingest + proxy 184 MB to analyse) before any watching, so ~1 match/day.
Storage 403s now defer the job to 00:05 GMT without using an attempt (`jobs.defer`). Owner
(2026-11-28): fine for now; would add a card later if it stays cheap and secure, possibly to
share privately with friends. Options next: (a) compute model inputs during ingest (saves the
184 MB proxy download; helpers add back ~140 MB), (b) card on B2 with a daily cap (~$0.01/GB),
(c) GPU via Modal with a card (setup in git history, commit 8749d4c). If friends get accounts:
security review of per-owner access first.

### Processing moved to Modal (GPU) (2026-11-28)
Owner added payment methods to Modal and Backblaze (with caps; B2 download cap raised).
`infra/modal/vball_app.py`: `wake` endpoint (bearer `VBALL_WORKER_WAKE_TOKEN`) called by the
API after queuing work, `sweep` every 30 min, `cpu_worker` (ingest/highlight, 4 cores),
`gpu_worker` (analyze, T4); the CPU worker starts the GPU worker for the analysis ingest
queues. Vercel API has `VBALL_WORKER_WAKE_URL` + token; Modal secret `vball` = production.env.
GitHub worker is a manual CPU backup (no schedule). Deploy: `PYTHONUTF8=1 uv run --with modal
modal deploy infra/modal/vball_app.py` (UTF-8 needed on Windows).

Measured: rally analysis of the 19-min set **80 s on the T4 (incl. first model download) vs
587 s on a GitHub runner**, same 45 rallies. Ingest (playback copy) is still CPU (~6 min on
GitHub; not yet timed on Modal). Parallel GitHub helpers (embed.yml) are now unused
(`VBALL_EMBED_SHARDS` defaults to 1 on Modal) and can be removed later. *(Later the same day:
helpers removed and DEPLOY.md rewritten for Modal in 9944ec4; a 20-min set went through Modal
end to end: playback copy 2 min 15 s, rallies 61 s.)*
Speed next: ingest on the GPU box (NVENC) or decode once for proxy + embeddings.

### Step 2 start: reference cuts on the site, 5-match model (2026-11-28)
- New match HJSC "Adam vs Caspian G2S1" (Court 3, 42 rallies; cloud video 19d09227…). Model
  2026-11-27.2 scored **0.965** on it unseen. Features in data/features/hjsc3.full.npz.
- Held-out experiments now run on Modal GPUs in parallel:
  `modal run infra/modal/vball_app.py::experiments --specs "name:k=v k=v;..."` (data on volume
  `vball-data`; results appended to ml/experiments/log.jsonl). Harness has `test=` (untouched
  test matches; harryxu) and `gap_weight` (loss weight on short gaps between rallies).
- Gap weighting (1/3/6): LOMO 0.968/0.968/0.964, LOVO 0.817/0.823/0.833, Harry Xu
  0.89/0.86/0.85 → within noise, **not adopted**. With 5 matches the recipe gets 0.968 on new
  matches from known gyms; unseen gyms ~0.82 → more gyms is the lever.
- **Production 2026-11-28.1** (5 matches, same recipe): Harry Xu 0.886 (vs 0.870), edges
  0.4/0.4 s. Published to the cloud; cloud copies of training matches recorded in
  metrics.trained_on/held_out_by_video; all cloud videos re-cut.
- **Attach reference cut** link on the video page: browser uploads the export to B2
  (presigned PUT), job kind `reference` (migration 0006, applied on Supabase via SQL editor)
  runs on Modal's CPU worker: `vball_ml.reference.align_cut` against the playback copy (50/50
  exact on HJSC G2S2), stores a `reference:balltime` label set, deletes the cut; cuts from
  another video are rejected (median match < 0.85).
- Next: cloud retraining from the site (gather cloud reference label sets + saved features +
  volume data, train on Modal GPU, LOVO/test gate, publish), then ball tracking (M16).
- Laptop quirk: from the owner's terminal `uv run python` fails ("No Python at ..."); give
  SQL for Supabase's SQL editor instead of alembic commands.

### Cloud retraining, player controls, ball-tracker R&D (2026-11-28)
- **Retraining from the site** (`vball_ml.retrain`, Modal `retrain`): original matches (volume
  `vball-data`, list = production recipe) + every site video with a reference cut and saved
  features (cloud copies of originals mapped in `data/cloud_links.json`, also on the volume).
  Leave-one-match-out per match; candidate vs production on the Harry Xu test; publishes if it
  has new data and is not worse (tol 0.005), then re-cuts all videos. Auto-starts from
  `start_workers` when a reference label set is newer than the production promotion and the
  last attempt (Modal Dict `vball-state`). Dry run: reproduced 0.886, declined (nothing new).
- **Player**: custom controls + own fullscreen (`rally-video.tsx`); browser controls never
  used (Edge ignored hidden controls in fullscreen). Rallies shaded on the seek bar. Owner
  confirmed fullscreen is clean.
- **Ball tracking R&D** (for stats, M16): VballNet (beach) 6% of rally frames on HJSC indoor
  footage → removed. **WASB** (indoor SFU volleyball weights, code MIT, weights terms unstated;
  in data/vendor + data/models/ball, not in git): 19% on the whole frame, **42% with 6 tiles
  of the 1080p original** (24% in dead time; smooth paths). Prior art: volleyball-stats uses
  WASB + YOLO/BoT-SORT + rules (~90% touches, needs a high sideline 4K camera); a project
  fine-tuned WASB on gym footage to F1 0.94. Plan: run tracking at ingest on the original
  (tiled), fine-tune on own gyms with tracker-proposed labels; players with RF-DETR (Apache)
  + BoT-SORT; then the name-picking grid (M20) and per-player touch reels (owner's request).
- Laptop disk: Docker's vhdx compacted 233 GB → 26.5 GB (C: 220 GB free).
- Deploy loose ends closed (2026-11-28, second PC): the backup worker workflow lost its dead
  `schedule` check; `production.env.example` describes Modal first and marks the GitHub
  dispatch settings as a fallback; DEPLOY.md explains the ball-only job and the backup
  worker's limits (CPU only, no ball tracking).

### Ball in the cloud, players, name grid (2026-11-29/30) — RESUME HERE
- **Ball (M16)**: WASB on 6 tiles of a 1024x576 decode at 30 fps (fp16), its own analyze job
  after rallies (`ball_only`), original deleted only after tracking succeeds; top-4 candidates
  per frame saved so `relink` jobs recompute paths without the GPU. Viterbi linking with a
  court prior (fixes far-court jumps), gap fill, and **arc fill** (gravity fit across peaks
  lost against a bright ceiling; HJSC G2S2 rally coverage 58.6% -> 62.0%). The detector itself
  rarely fires in the top 10% of the frame (0.6% of rally frames): the real fix is fine-tuning
  WASB on our gyms with arc-filled / linked positions as pseudo-labels (next ball step).
- **Players (M15)**: RF-DETR Small + ByteTrack at 5 fps in rallies; bystanders dropped; net
  line refitted per rally (prefers 6 players, lower in frame) so our side follows camera moves.
- **Name grid (M20)**: OSNet-AIN re-ID per track -> `people.json` / `people.jpg` /
  `people_emb.bin`; on the video page "Name players": type a name, pick 1-2 photos, "More like
  these" refills with look-alikes; roster saved as `roster.json`; labels drawn on the boxes.
  Live on HJSC G2S2; waiting for the owner's feedback.
- **Name matching from owner feedback (2026-11-30, second PC)**: names first went on every
  teammate (similarity alone; same kit), then on a look-alike teammate. Now: "not them"
  examples (everyone on screen with a pick, unpicked grid photos saved as roster `not_tracks`,
  other people's picks); score = mean of the 5 closest picks minus mean of the 5 closest "not
  them"; > 0.01 makes a candidate and each frame shows a name on its best candidate only.
  Measured on HJSC G2S2 (owner's 27 picks, each held out with its scene unseen): ranked first
  among players on screen 26/27, named 26/27; best other player in those scenes would be named
  1/27 (the old fixed 0.05 margin named him 0/27 of the time it mattered: 0:08 was 0.023).
  Track joining across gaps was tried and removed (joined picks to other people: 108 -> 114).
  Boxes slide between 5 fps samples. Known limit: ByteTrack sometimes swaps two people inside
  one track (track 5's photo is another player), and the re-ID crops are small; fixing those
  means splitting tracks on appearance change and sharper crops in the worker (Modal redeploy).
- **Swapped tracks split in the worker (2026-12-01, second PC)**: ByteTrack sometimes swaps
  who it follows when players cross, and the description came from only the first 2.4 s of a
  track (6 crops) while the photo could come from anywhere (track 5 described as the owner,
  pictured as another player). Now `Appearance` keeps a 128x256 crop (OSNet input, one resize)
  every 0.4 s along the whole track; `split_tracks` cuts a track where the mean look of the two
  sides is below 0.75 (binary segmentation, >= 3 samples a side); each piece gets its own
  description and photo; sides are voted after splitting. Re-tracking a video keeps the owner's
  names: `carry_over` maps each old track to the new piece holding its photo box (re-runs give
  identical boxes: 1487/1488 on 3 rallies). Verified locally with production's models (OSNet-AIN
  zoo checkpoint `1SigwBE6...` matches production descriptions at 0.999): 236 cuts in 770
  tracks; cut points checked by eye (< 0.7 ~9/10 real swaps, 0.7-0.75 ~8/10, 0.75-0.8 ~4/10,
  mostly front/back turns, so 0.75); all 27 picks carried; held-out naming 25/27 first, 26/27
  named, 2/27 others (unchanged within noise; that test can't see swaps). Needs a Modal deploy
  and a players-only re-run (`params {"ball_only": true, "players_only": true}`).
- **Deployed + re-run on HJSC G2S2 (2026-12-01)**: 770 tracks -> 1006 pieces (236 cuts, same
  as locally), the owner's name and all 27 picks / 21 not-picks carried over; at 0:08 his box
  is named; his name shows in 1837 sampled frames (1445 before). Follow-ups from looking at the
  result: a piece's photo is now its most typical larger crop, not the biggest box (the biggest
  was often someone crossing in front, so photos showed the wrong player); the web naming bar is
  0.03 for "-split" pipelines (held-out picks: named 26/27, best other 1/27; 0.01 would wrongly
  name others 3/27), 0.01 for older videos.
- **Ball self-training round 1 (2026-12-01)**: `vball_ml.ball_train` turns the linked +
  arc-filled path inside Balltime rally times into pseudo-labels and fine-tunes WASB on 3-frame
  tile clips (6 matches, originals on volume `vball-data` under `ball/`). Cross-gym test (train
  HJSC -> test TFC and back): ball shown 72-82% of rally time vs 43-66%, 99%+ of old confident
  detections kept, the new detector *detects* 54-69% of peaks the old path only filled in.
  Crops checked by eye: HJSC dome 24/24 real ball; TFC false hits were still fixtures, fixed by
  `drop_fixtures`; brief jumps to other courts fixed by `drop_spurs` (jumps ~3x fewer). Final
  model trained on all 6 = `models/ball/wasb_vball_selftrained1.pth`. Re-tracking without the
  original reads the 720p playback copy (G2S2: 72% vs 80% from the original, old 62%);
  `no_players` skips players. Live; HJSC G2S2 + Alan Song re-tracked; owner: "looks good".
  Cost note: tracking 6 matches on 6 GPUs at once triggered a Modal GPU-limit email and ~$3.5;
  training functions now cap at 3 GPUs. Next round: track only rally time, smaller machines.
- **Touch detection (M18) first results (2026-12-02, second PC)**: `vball_ml.touches` cuts each
  rally's ball path into gravity arcs; arc boundaries (cover 94-98% of Balltime's actions) are
  scored by a logistic-regression model on ball motion, position, rally timing and the nearest
  player box; one touch per 0.45 s. Answer key: Balltime action lists for all 8 matches in
  `ml/references/*.balltime_actions.txt` (read from the owner's account before the trial ends).
  Leave-one-match-out F1 (within 1 s), model vs rules: HJSC G2S2 0.84 / 0.79, Alan Song 0.73 /
  0.75 (approximate alignment), HJSC Caspian 0.83 / 0.76, **TFC Carlos G1 S1 (gym not in
  training) 0.79 / 0.73**; mean 0.80 / 0.76. Some "misses" are real touches Balltime doesn't list.
  Model trained on all four: `ml/src/vball_ml/touch_model.json`. Ball + players now also tracked
  for Caspian, Carlos G1 S1 and G1 S2. Next: run touches in the cloud job, show them on the
  video page, then action types (M19).
- **Touches on the site (2026-12-03)**: worker step `find_touches` (after ball + players, CPU,
  ~5 s/video; `touches_only` jobs for already-tracked videos), API `GET /videos/{id}/ball-touches`
  (the old hand-marking API keeps `/touches`), video page: "Show touches" ticks on the seek bar,
  touch count per rally, clickable touch times for the current rally. Who touched is not shown:
  side/track attribution is wrong for ~2/3 of opponent touches (Caspian, vs Balltime "by").
  Owner's review: ~85% right; serves missed or doubled, blocks not counted, some net touches
  missed. Fixes: `fix_serves` (one serve per rally at the first arc travelling >= 0.1; serves
  found 132 -> 148 of 179 across the 4 matches, unseen-gym F1 0.79 -> 0.82) and
  `rescue_reversals` (fast reversal at a player's raised hands 0.15-0.7 s after a touch: blocks
  and sets at the net; 6 of 6 checked by eye real after the height condition). All 5 videos
  re-run (version touches-arcs-logreg-serves-reversals-v3). Still missed: shanked receptions after
  aces. Next: side/player attribution, then action types (M19).
- **Action types (M19, first version, 2026-12-03)**: `vball_ml.actions` (per-touch flight in/out
  + place in the rally -> multinomial logistic regression; rally grammar from Balltime's lists ->
  Viterbi; labels aligned to our touches in order per rally). Held-out accuracy: G2S2 80%,
  Caspian 64%, Carlos G1 S1 70%, Alan Song 49% (volleyball order alone 40-66%); errors mostly
  neighbours (serve/reception, set/attack, attack/dig). Live: every touch gets a best-guess type
  (bundled `action_model.json`), shown next to touch times on the video page; all 5 videos re-run.
  Sides from types (possession changes at reception/dig/free ball received): "same team as the
  previous touch" 82% right on Caspian, vs ~50% from screen-position clues (tested and dropped).
  Next: better flight features and more Balltime-labelled matches for types; then sides on the
  site (one anchor per rally, e.g. a named player clearly at the ball) and names on touches.
- **Touch fixes from the owner's review of types (2026-12-03)**: the owner saw extra "touches"
  on the serve's flight (G2S2 rally 25: four labels in 2 s, all the serve), the dig right after a
  hard attack missed (Alan Song 1:23, so later labels shifted) and quick attacks missed. Counted
  across the 4 labelled matches: ~1 serve in 10 had extras, ~1 attack in 5 missed. Fixes (all in
  `touches.select`, used by the site and by `touch_train`): `not_touches` (ball goes on the same
  way at nearly the same speed = an arc-fit split), `decode` lets two strong touches (velocity
  jump >= 1.2) be 0.3 s apart, `serve_at_hit` (slow toss then a hard hit: the hit is the serve).
  Held-out F1: G2S2 0.850 -> 0.866, Alan 0.721 -> 0.726, Caspian 0.824 -> 0.848, Carlos 0.814 ->
  0.832; serve-flight extras 21 -> ~14. Types retrained on the new touches: G2S2 80 -> 84%,
  Caspian 64 -> 69%, Carlos 70 -> 75%, Alan 49 -> 48%. Both reported moments now right. Not
  fixed: quick attacks where the tracker loses the ball for ~1 s (G2S2 168.5 s); a "lost ball
  after a touch" rescue found ~half real and lowered F1 on 3 of 4, so it's not shipped. Version
  touches-arcs-logreg-serves-reversals-v4.
- **Stats engine + stats page (M21, first version, 2026-12-18, new laptop)**: `vball_core.stats`
  (pure Python, no ML) turns the active analysis's touches.json and the video's rallies (with
  edits) into match stats; `GET /videos/{id}/stats`; web `/videos/{id}/stats` (a "Stats" link on
  the video page when touches exist). Which team touched: serving side per rally from the serve's
  direction (ball goes up the frame to the next touch = near side served), else the serve's
  height vs the match's other serves (only when both groups exist and are >= 60/1000 apart);
  then possession flips at Reception / Dig / Free Ball Received and after 3 touches. Near side =
  us. Page: summary tiles, team table (serves, serves that ended the rally, receptions, sets,
  attacks, attacks that ended the rally, digs, free balls), "Our players (rough)" table (touch
  on our side -> nearest tracked player -> name via the name grid's look-alike matching), rally
  table (served by, last touch). Every count opens its moments; clicking one plays it. Labelled
  as heuristics on the page. **Not yet checked against real data** (this laptop has no storage
  keys): next is to compare the serve-side rule and team counts with Balltime's "by" on the 4
  labelled matches, then point winner / score (M17). Verified: unit tests (engine, per-player
  table), mypy, ruff, web typecheck/lint/tests/build.
- **Stricter per-player touches (2026-12-18)**: owner checked his own touches on Alan Song: 1 of
  13 credited to him was his (the name grid finds him well; the touch-to-player step was the
  problem). The per-player table now counts a touch for a named player only when the ball is at
  their box (within 0.2 box heights, or up to 0.6 above the head and at most 0.25 widths beside
  it, for hands-up touches) at that moment, with boxes slid between their 5 fps samples as on the
  video page; nobody else within 0.5; that box on our side; not the other team's touch by the play
  order. Unsure touches are left out and counted by reason under the table. Rules of thumb, not
  tuned on any video; the API now sends the ball position with each moment. Owner to re-check
  Alan Song plus one other match. Clicking a player's name plays all their touches back to back.
- **Stats measured against Balltime (2026-12-18)**: `python -m vball_ml.stats_eval DATA_DIR`
  pairs each video folder (touches.json + players.json, as stored) with the Balltime reference it
  agrees with best and reports touches / types / serving side / team / "ball at one of our
  players" / counts per team and type. Data read from B2 with a read-only key (no database:
  rallies come from the reference alignment). Results (stats-v1):
  | Match | Touch F1 (P / R) | Types right | Serving side | Team per touch |
  |---|---|---|---|---|
  | HJSC G2S2 | 0.87 (0.85 / 0.90) | 83% | no "by" in reference | – |
  | HJSC Caspian | 0.85 (0.83 / 0.88) | 67% | **30%** (40/40 decided) | **43%** (157/157) |
  | TFC Carlos G1 S1 | 0.86 (0.84 / 0.87) | 74% | no "by" | – |
  Serving side is worse than chance: the rule "ball goes up the frame = near side served" is
  backwards for a low tripod (the near server's contact is near the TOP of the frame, y 30-250;
  the far server's at y 330-460). On Caspian: that rule flipped 79% (26/33), "side of the player
  the ball is at when served" 65% (22/34). Per-player rule step 1 (ball at exactly one player,
  ours): Balltime's touches by us 21% "ours", 59% "crowded"; by the opponent 11% "ours" (false),
  85% "crowded": the crowd check (anyone within 0.5 box heights) fires on most touches.
  Only Caspian (in the bucket) has "by" labels; Big Chillin G2 S1 and TFC finals S2 have them in
  ml/references but their videos aren't in the bucket. Next: per-video calibration of the serve
  direction (sign set by the player-at-serve votes, so no camera assumption), and more matches
  with "by" labels before trusting any team / per-player number.
- **Serve direction per video (stats-v2, 2026-12-18)**: no camera assumption. Rallies where the
  server is visible (ball half a box height above a tracked player at the serve, within half a
  width beside them) vote with that player's near/far side; the serve's up/down direction that
  agrees most decides for the whole video (>= 3 more agreeing than disagreeing and >= 60%).
  Rallies whose direction can't be read use their server's side, then the serve height (either
  way up). The API now also reads players.json for /stats. Measured with stats_eval:
  | Match | Direction worked out (votes) | Serving side right | Team per touch right |
  |---|---|---|---|
  | HJSC Caspian | far side's serves go up (19 / 9) | 30% -> **75%** (30/40) | 43% -> **61%** (95/157) |
  | HJSC G2 S2 | far side's serves go up (20 / 8) | no "by" | no "by" |
  | TFC Carlos G1 S1 | far side's serves go up (21 / 9) | no "by" | no "by" |
  All three (low tripods) worked out the same direction independently. Remaining team errors
  come mostly from wrong action types (67% right on Caspian) chaining through possession, and
  from rallies whose first found touch isn't the serve. Per-player step 1 unchanged ("crowded"
  on most touches): next after types.
- **Action types: label-order bug fixed, model retrained (2026-12-21)**: reading a Balltime list
  sorted (time, name), so a serve and its reception in the same whole second came out as
  Reception, Serve: the type model was trained and judged on swapped serve/reception labels
  (most "Serve<->Reception" errors). Fixed (sort by time only, keep the list's order) in
  vball_ml.actions and vball_ml.touches. Retrained on the three stored matches with aligned
  references (alan_song has no alignment file in the repo, so it dropped out). Leave-one-match-
  out type accuracy: G2S2 83 -> 94%, Caspian 77 -> 82%, Carlos G1 S1 72 -> 81% (mean 77 -> 86%).
  Tried and dropped (worse held out): player-box features (75.7%), a "before the serve" class
  (76.5%). Type inference moved to `vball_core.action_types` (numpy, now an API dependency);
  `GET /stats` re-types the stored touches with the bundled model, so a retrained model reaches
  the site without reprocessing videos (the video page still shows the worker's stored types
  until the worker is redeployed). stats_eval `--types held-out` (default) judges each match with
  a model trained on the others: Caspian team per touch 61% -> **70%** (110/157), serving side
  75%. Remaining: per-player "crowded" rule, missed/extra serves, attack/set confusion.
- Next: check stats against Balltime; owner feedback on names; WASB self-training round 2 (labels from the new detector); faster ball job (~20 min/match); names
  across matches; touch detection + stats for our named players (no manual labelling).

## Decisions to remember

- **Storage budget.** Originals from phones are large (≈4–8 GB per hour at 1080p). Plan for M4:
  after a successful ingest, keep a ~720p H.264 proxy (≈1 GB/hour) and delete the original, so
  several matches fit in the free tier. A 4K hour-long original (>9 GB) can't be uploaded at all
  under the cap; record 1080p.
- **Local S3** is SeaweedFS; it allows any origin by default, R2 does not (hence the script).
- **Tests never read `.env`** (`conftest.py` disables it) so local config can't change results.

## Local environment notes

- `.env` (repo root) and `apps/web/.env.local` hold local config; both git-ignored, so they
  must be recreated on a new machine:
  - `.env`: copy `.env.example`, set `VBALL_SUPABASE_URL=https://hkfzpbzivnnwspckzjbi.supabase.co`
    and `VBALL_CORS_ORIGINS=http://localhost:3000,http://localhost:3100`.
  - `apps/web/.env.local`: `NEXT_PUBLIC_API_URL=http://localhost:8000`,
    `NEXT_PUBLIC_SUPABASE_URL=https://hkfzpbzivnnwspckzjbi.supabase.co`,
    `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY=` (Supabase → Project Settings → API Keys →
    publishable key), `NEXT_PUBLIC_AUTH_GOOGLE_ENABLED=false`.
- New machine setup: install Docker, uv, Node 22+, pnpm, ffmpeg; `uv sync`; `pnpm install`;
  `docker compose -f infra/docker/compose.yaml --env-file .env up -d --build`;
  `pnpm --filter @vball/web dev -p 3100`. If the new machine's web app runs on another
  port, add `http://localhost:<port>/auth/callback` to Supabase → Authentication → URL
  Configuration.
- Pending from the owner: Cloudflare R2 account + `vball` bucket + API token (see M3 notes);
  or say to switch to Backblaze B2 (no card needed).
- Port 3000 is taken on the dev PC; the web app runs on 3100 (`pnpm --filter @vball/web dev -p 3100`).
- Test env vars for S3 upload tests are in `.env.example` (`VBALL_TEST_S3_*`).
- Windows blocks running `.venv\Scripts\*.exe`; run tools as `uv run python -m pytest`,
  `python -m mypy`, `python -m alembic`.
- New laptop (2026-12-18): even `.venv\Scripts\python.exe` is blocked, so `uv run` fails. An
  untracked local helper `vpy.cmd` (+ `.vpy\boot.py`, excluded through `.git/info/exclude`) runs
  uv's own Python with `.venv\Lib\site-packages`: `.\vpy.cmd -m pytest|mypy|ruff`. pnpm isn't
  installed: `corepack pnpm ...`. No ffmpeg, no storage keys in `.env` yet.
