# SupportOS API — Cloud Run deployment runbook

Last updated: 2026-12-30 (Phase 3 deployed: API revision
`supportsos-api-v2-00005-wq9` + Groq voice secret + voice service on GCE VM
`supportos-voice` behind the Vercel `/voice-api` rewrite — see "Phase 3
production deployment". Prior update: 2026-12-13 Step 5 production
finalization executed: production promotion on `supportos-five` +
production-only CORS on `supportsos-api-v2` revision `00004-m66` + approved
cleanup deletions).
This runbook records identifiers, URLs, digests, and
**environment variable names only** — never secret values. There is ONE
canonical truth: the service **`supportsos-api-v2`**. The old
`supportsos-api` service has been **deleted** (both representations —
see "Deprecated old service" below); do not recreate or point traffic
at its former URLs.

## Status: PRODUCTION LIVE on supportos-five + v2 backend (2026-12-13, Step 5)

**Production is live at `https://supportos-five.vercel.app`** (Vercel
deployment `dpl_7N3KU1FUftHNczTvYn6KPeKTFxRM`, target `production`,
Ready; aliases `supportos-five.vercel.app` and
`supportos-support-core-ai.vercel.app`). Its JS bundle bakes
`NEXT_PUBLIC_API_URL` =
`https://supportsos-api-v2-702251846711.asia-south1.run.app` (verified in
the production bundle and by browser network URLs — no old
`supportsos-api` URL). The repo README "Live Demo" now links to
`https://supportos-five.vercel.app` (superseding the fx0 preview URL).

Canonical service **`supportsos-api-v2`** revision
**`supportsos-api-v2-00004-m66`** is `Ready=True` and serving 100% of
traffic. It runs the same image
`sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183`
(tag `sha-24a435a`, source commit `24a435a`: the supervisor-notes snapshot
fix) with **production-only CORS** (see CORS section; the preview regex
was removed in this revision). Health:
`GET /api/health` → `200 {"status":"ok","version":"1.0.0"}` on both
`https://supportsos-api-v2-702251846711.asia-south1.run.app` and
`https://supportsos-api-v2-fjoktf5tca-el.a.run.app`.

**Cold-start measured (Step 5 preflight, honest measurement):** the
first timed health request after a >9h idle gap (previous revision
Ready since 2026-12-13T02:02Z, min-instances 0) took **69.99s total**
(HTTP 200; Cloud Logging shows the new instance starting at
2026-12-13T11:12:42Z — "Starting new instance. Reason: AUTOSCALING" —
with the app fully initialized at 11:13:51Z; graph construction reported
9.96s). The immediately following warm health check took 0.247s.
The post-CORS-lock-down revision was warm (health ~0.3s), so no second
cold measurement was attempted or fabricated.

Supervisor-notes leak **closed and verified live** (fix wave, unchanged
on this revision's image): the unauthenticated snapshot returns
`supervisorNotes: null`; wrong-token gated calls return `401`.

**Step 5 cleanup deletions EXECUTED (approved):** defective secret
version `supportai-supervisor-token:1` **disabled** at
2026-12-13T11:23:02Z (v2 remains `enabled`; the secret itself was NOT
deleted), and the deprecated old service `supportsos-api` **deleted**
(gcloud delete of the v2 representation at 11:24:41Z, then the v1
Knative representation at 11:29:48Z — see "Deprecated old service").
The old URLs now return `404` (Google Frontend); `supportsos-api-v2`
health remained 200 throughout. No other services, projects, service
accounts, secrets, or GHCR versions were deleted.

History (one line): the original `supportsos-api` service's first revision
failed with `ContainerPermissionDenied` because the GHCR package was
private; the user flipped it to public and the same deploy then succeeded.
A later `services update --image` split that service's control/data plane,
which is why **`supportsos-api-v2`** was created fresh and is canonical.

## Phase 3 production deployment (2026-12-30) — voice channel + Monitoring

Deployed from merged `master` commit **`34723ed`** (PR #6 Phase 3 + PR #7
STUN/Vercel-proxy fix).

### API (supportsos-api-v2) — new revision `supportsos-api-v2-00005-wq9`

- Image (Artifact Registry, pinned by digest):
  `asia-south1-docker.pkg.dev/supportos-demo/supportos-api/supportos-api@sha256:118110b699e0f124d79c64b5412e95ae1024b20bbb66de9b6e8ce70c6b76e78f`
  (tag `sha-34723ed`; repo `supportos-api`, location `asia-south1`).
- Built with **Cloud Build** (`cloudbuild.googleapis.com` enabled 2026-12-30;
  `builds submit --config=cloudbuild.api.yaml`, machine `E2_HIGHCPU_8`, build id
  `3dc5dfcb-95b8-455c-9c2c-c23622f1b1cd`, 10:23:24Z → 10:27:09Z ≈ 3m45s).
  Command (from `Advanced_apps/SupportOS`):
  ```bash
  CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
  gcloud builds submit --config=cloudbuild.api.yaml --substitutions=_TAG=sha-<commit> \
    --project=supportos-demo --quiet .
  ```
  `.gcloudignore` excludes `.env`, docs, frontend, voice, tests etc. from the
  Cloud Build upload.
- New secret: **`groq-api-key:1`** → env `GROQ_API_KEY` (fast Groq models for
  `channel="voice"` turns; text chat keeps Gemini). Runtime SA already had
  per-secret `secretmanager.secretAccessor` on this new secret. Secrets on the
  revision: google-api-key:1, pinecone-api-key:1, supportai-supervisor-token:2,
  **groq-api-key:1**. Plain env unchanged (production-only CORS, tracing off).
- Deploy command used (full run deploy; same resources as runbook Deploy
  section):
  ```bash
  CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
  gcloud run deploy supportsos-api-v2 \
    --image=asia-south1-docker.pkg.dev/supportos-demo/supportos-api/supportos-api@sha256:118110b699e0f124d79c64b5412e95ae1024b20bbb66de9b6e8ce70c6b76e78f \
    --project=supportos-demo --region=asia-south1 \
    --cpu=1 --memory=4Gi --timeout=900 --concurrency=5 \
    --min-instances=0 --max-instances=1 \
    --service-account=supportos-runtime@supportos-demo.iam.gserviceaccount.com \
    --set-secrets=GOOGLE_API_KEY=google-api-key:1,PINECONE_API_KEY=pinecone-api-key:1,SUPPORTAI_SUPERVISOR_TOKEN=supportai-supervisor-token:2,GROQ_API_KEY=groq-api-key:1 \
    --env-vars-file=/tmp/opencode/supportos-v2-env-phase3.yaml \
    --ingress=all --no-invoker-iam-check --cpu-throttling --quiet
  ```
  (`/tmp/opencode/supportos-v2-env-phase3.yaml`: `LANGCHAIN_TRACING_V2: 'false'`
  + `SUPPORTAI_CORS_ORIGINS: 'https://supportos-five.vercel.app'` only.)
- Verified: `/api/health` 200; CORS preflight prod origin 200 / look-alike
  400; voice-channel turn (`channel="voice"`) SSE `run_completed` 200 (reply
  produced through the Groq voice path). Rollback: `update-traffic` to
  `supportsos-api-v2-00004-m66` (previous digest unchanged).

### Voice service — why a VM (not Cloud Run)

Cloud Run services only accept HTTP(S) L7 ingress; SmallWebRTC media is UDP
peer-to-peer, so Cloud Run cannot host the voice bot. The voice service runs on
a **GCE VM with a public IP + UDP firewall**; WebRTC signaling goes through a
same-origin **Vercel rewrite** so the HTTPS site never hits mixed content.

| Item | Value |
|---|---|
| VM name / zone | `supportos-voice` / `asia-south1-a` |
| Machine / disk | `e2-small` (2 shared vCPU, 2 GiB) / 20 GB `pd-standard` |
| OS image | `ubuntu-2404-lts-amd64` (ubuntu-os-cloud) |
| External IP (static) | `34.93.81.112` — address `supportos-voice-ip` (regional, asia-south1) |
| Network / tag | `default` / `supportos-voice` |
| Firewall rules | `supportos-voice-http` (tcp:8100 from 0.0.0.0/0), `supportos-voice-media` (udp:32768-60999 from 0.0.0.0/0) |
| Runtime | systemd `supportos-voice.service` → `/opt/supportos/venv/bin/python -m voice` on 0.0.0.0:8100 |
| Code | `/opt/supportos/repo` (git clone of public repo, master) |
| Env file | `/opt/supportos/voice.env` (600; names only: `DEEPGRAM_API_KEY`, `GROQ_API_KEY`, `ELEVENLABS_API_KEY`, `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID`, `SUPPORTOS_BRAIN_URL`, `SUPPORTAI_VOICE_CORS_ORIGINS`, `SUPPORTOS_VOICE_HOST=0.0.0.0`, `SUPPORTOS_VOICE_PORT=8100`, `SUPPORTOS_ICE_SERVERS=stun:stun.l.google.com:19302`) |
| Brain | `SUPPORTOS_BRAIN_URL=https://supportsos-api-v2-702251846711.asia-south1.run.app` |

- The bot's ICE config comes from `SUPPORTOS_ICE_SERVERS` (PR #7, `voice/app.py`
  passes `IceServer` objects to `SmallWebRTCRequestHandler`). Without server-side
  STUN a NATed VM only advertises private host candidates and ICE fails.
  Media ports are the Linux ephemeral range 32768-60999 (matches the firewall).
- Vercel: `frontend/vercel.json` rewrite `/voice-api/:path*` →
  `http://34.93.81.112:8100/:path*`; env `NEXT_PUBLIC_VOICE_API_URL=/voice-api`
  (Config, Preview+Production). Production deployment
  `dpl_6b7TBcn1tBGoeCJYv1gytxkws5oi` (`https://supportos-nqtdo78uz-support-core-ai.vercel.app`)
  promoted; alias `supportos-five.vercel.app` verified serving the new bundle
  (contains `/voice-api` and `Monitoring`).
- Verified: VM `/api/health` → `webrtcReady:true`, stt `deepgram`, tts
  `elevenlabs` (external IP 200); proxy `GET https://supportos-five.vercel.app/voice-api/api/health`
  200; proxy `POST /voice-api/api/offer` reaches FastAPI (400 ticketId required);
  `pytest tests/voice` on the VM: 39 passed. Not yet verified with a real-mic
  WebRTC call through the production site — do one manual Voice-tab call.

**Redeploy voice code** (after a new master commit):
```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud compute ssh supportos-voice --project=supportos-demo --zone=asia-south1-a --quiet \
  --command='cd /opt/supportos/repo && git pull --ff-only && cd Advanced_apps/SupportOS && /opt/supportos/venv/bin/pip install -q -r voice/requirements-voice.txt && systemctl restart supportos-voice'
```

**Costs (approx, asia-south1)**: e2-small $0.0201/hr ≈ $14.70/mo; static IP
in-use $0.005/hr ≈ $3.65/mo; 20 GiB pd-standard ≈ $0.96/mo → **≈ $19.3/mo**
(~₹1,700/mo) running 24/7. A stopped VM still bills disk + attached static IP
(≈ $4.6/mo). Cloud Build build ≈ 3m45s on E2_HIGHCPU_8 (one-off, cents);
Artifact Registry image ~1.9 GB ≈ $0.19/mo. Cloud Run API stays min-instances 0
(request-billed); Vercel Hobby unchanged. Trial credit ₹27,732 runs to
2027-03-13 — VM burn fits comfortably. New APIs enabled 2026-12-30:
`compute.googleapis.com`, `cloudbuild.googleapis.com`.

**Teardown voice** (if needed):
```bash
gcloud compute instances delete supportos-voice --project=supportos-demo --zone=asia-south1-a --quiet
gcloud compute addresses delete supportos-voice-ip --project=supportos-demo --region=asia-south1 --quiet
gcloud compute firewall-rules delete supportos-voice-http supportos-voice-media --project=supportos-demo --quiet
# then remove frontend/vercel.json rewrite + NEXT_PUBLIC_VOICE_API_URL and redeploy the frontend
```

## Identifiers (canonical)

| Item | Value |
|---|---|
| GCP project ID | `supportos-demo` (created new for this deployment) |
| GCP project number | `702251846711` |
| Billing account | `01B17D-7CA3F7-1BC079` ("My Billing Account", INR Free Trial, ₹27,732 welcome credit, trial ends 2027-03-13) |
| Region | `asia-south1` |
| **Canonical Cloud Run service** | **`supportsos-api-v2`** |
| Canonical service URL (legacy form) | `https://supportsos-api-v2-702251846711.asia-south1.run.app` |
| Canonical service URL (status form) | `https://supportsos-api-v2-fjoktf5tca-el.a.run.app` |
| **Current revision** | **`supportsos-api-v2-00004-m66`** (`Ready=True`, serving 100%; same leak-fix image + production-only CORS with preview regex removed; deployed 2026-12-13 in Step 5 via `run deploy` full spec) |
| Previous revision | `supportsos-api-v2-00003-td2` (leak-fix image + tightened preview CORS regex; serving 100% before the Step 5 lock-down) |
| Original v2 revision | `supportsos-api-v2-00001-trl` (previous image digest below) |
| Previous GHCR digest (image index) | `sha256:3b1d72a8725d1ef555dbd344e1c2c5469daf9b2a534a493ea74a048f5de9c22e` (tag `sha-d4e6233`, rollback target — see Rollback) |
| Runtime service account | `supportos-runtime@supportos-demo.iam.gserviceaccount.com` |
| GHCR image (current) | `ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-24a435a` |
| GHCR digest (current, image index) | `sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183` |
| GHCR linux/amd64 manifest (current) | `sha256:16bbc6afe03744659aa8d06c6d1d1e531da3088c25388bb2b3f096be74ef3be1` |
| GHCR package version id (current tag) | `1755399615` (previous tag `sha-d4e6233` is version `1755019074`) |
| GHCR package visibility | `public` |
| Source commit (current) | `24a435a` (leak fix on top of `e487bac`) |

### Deprecated old service — DELETED in Step 5 (closed)

- Legacy service `supportsos-api` is **deleted (executed 2026-12-13,
  approved)**. This service had two split representations (the Task 7
  `services update --image` split): the prescribed
  `gcloud run services delete supportsos-api … --quiet` at
  **2026-12-13T11:24:41Z** deleted the v2-API representation (latest
  ready revision `supportsos-api-00004-ntc`; its status URL then 404'd,
  but the legacy hostname still served the app). The remaining v1
  Knative representation (latest ready revision
  `supportsos-api-00005-x9w`, UID matched via list + a read-only REST
  GET) was then deleted via the v1 Knative REST `DELETE` at
  **2026-12-13T11:29:48Z** (HTTP 200, same project/region/service — the
  `gcloud`/beta/alpha `describe` leaves cannot see this representation).
  Afterward `gcloud run services list` shows only `supportsos-api-v2`,
  and both old URLs (`…702251846711…` legacy and `…-fjoktf5tca-el…`
  status) return Google-Frontend `404`. Nothing pointed at the old URLs
  before deletion: the production bundle and browser network calls were
  verified against the v2 URL first. Do not recreate this service name.
- Defective secret version `supportai-supervisor-token:1` (65-byte payload
  with trailing newline — see history below) was **disabled at
  2026-12-13T11:23:02Z** (`gcloud secrets versions disable 1 …`, exit 0;
  verified states afterwards: v1 `disabled`, v2 `enabled`). The secret
  itself was **not deleted** and v1 was not destroyed; no serving
  revision references v1 (canonical v2 uses `:2`), and gated raw-state
  still returned 200 with the correct token after the disable.

## Service configuration (as deployed on supportsos-api-v2)

- Image: pinned by digest (above), never by tag
- CPU `1`, memory `4Gi`, timeout `900` (seconds), concurrency `5`
- Min instances `0`, max instances `1`
- Ingress `all`, `--no-invoker-iam-check` (public invoker access)
- CPU throttling enabled (`run.googleapis.com/cpu-throttling: "true"`) —
  request-based billing: CPU is allocated only while processing requests,
  so an idle (min=0) service accrues no instance charges
- Runtime identity: `supportos-runtime@supportos-demo.iam.gserviceaccount.com`
- Startup CPU boost: enabled by the platform default

## Environment (names only)

Plain env vars (the full plain set, currently deployed on revision
`supportsos-api-v2-00004-m66`):

- `LANGCHAIN_TRACING_V2=false`
- `SUPPORTAI_CORS_ORIGINS` — exact-origin allowlist (production only
  since Step 5). See "CORS state".
- ~~`SUPPORTAI_CORS_ORIGIN_REGEX`~~ — **removed in Step 5** (the
  env-vars file form replaces the full plain set; verified absent on
  the current template).

Secret-backed env vars (Secret Manager secret name : version):

- `GOOGLE_API_KEY` ← `google-api-key:1`
- `PINECONE_API_KEY` ← `pinecone-api-key:1`
- `SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:2`
  (version 2 is the newline-free 64-byte payload; version 1 had a trailing
  newline — see "Supervisor secret defect (history)" below. Local copy of
  the generated token value held outside the repo — path and value never
  recorded here)

Secrets were created from 600-permission temp files under `/tmp/opencode`
via `gcloud secrets versions add --data-file`; values were never printed.
The runtime service account holds `roles/secretmanager.secretAccessor`
**only on these three secrets** (per-secret bindings; no project-level grant).

## CORS state

Verified default (code, `support_api/app.py`): when `SUPPORTAI_CORS_ORIGINS`
is unset, the app allows only `http://localhost:3000` and
`http://127.0.0.1:3000` (`DEFAULT_ORIGINS`).

Current deployed state on `supportsos-api-v2` (revision
`supportsos-api-v2-00004-m66`, Step 5 production lock-down — **final**):

- `SUPPORTAI_CORS_ORIGINS` = `https://supportos-five.vercel.app` **only**
  (single exact entry; preview origins and the secondary alias removed).
- `SUPPORTAI_CORS_ORIGIN_REGEX` = **absent** (removed; the env-vars-file
  form replaced the full plain set). The previous tightened pattern
  `^https://supportos(-[a-z0-9]+-support-core-ai)?\.vercel\.app$` (fix
  wave, revision `00003-td2`) no longer applies.

Verified on revision `supportsos-api-v2-00004-m66` (2026-12-13):
preflight `OPTIONS /api/tickets` for `https://supportos-five.vercel.app`
→ `200` with `access-control-allow-origin: https://supportos-five.vercel.app`;
preflight for the fx0 preview origin
(`https://supportos-fx0kxac2w-support-core-ai.vercel.app`) → `400`
"Disallowed CORS origin" with no allow-origin header; preflight for
`https://supportos-evil.vercel.app`, `https://evil.example`, and the
secondary alias `https://supportos-support-core-ai.vercel.app` → `400`
rejected. Health `200` on both v2 URL forms. (On the previous revision
`00003-td2`/`00002-kgz`, hashed previews and both production aliases
were allowed and look-alikes rejected — that was the temporary
pre-production state.)

## APIs enabled (only these)

- `run.googleapis.com`
- `secretmanager.googleapis.com`

(`iam.googleapis.com` was not needed: service-account creation and IAM
bindings succeeded without explicitly enabling it.)

## Budget guardrail: attempted, rejected by budgets API on trial account

Attempted (2026-12-12): a ₹500 INR monthly budget on billing account
`01B17D-7CA3F7-1BC079`, filtered to `projects/supportos-demo`, with 50%
current-spend and 50% forecasted-spend threshold rules.

Exact failure (excerpt; full text begins with the caller's permission
denial on the billing account): `Cloud Billing Budget API has not been
used in project gmail-auth-53747 before or it is disabled...
reason: SERVICE_DISABLED` (consumer `projects/gmail-auth-53747`, service
`billingbudgets.googleapis.com`).
Enabling that API in the consumer/auth project would mean modifying a
pre-existing project, which is out of bounds, and enabling extra APIs in
`supportos-demo` was not approved. No budget was created; **no budget/cap ID
exists**. Do not invent a spend cap — instead:

- The **Free Trial hard cap** is the binding control: the trial account
  cannot accrue charges beyond the ₹27,732 welcome credit, and the trial
  ends 2027-03-13.
- The service is configured for strict zero idle spend (min instances 0 +
  request-based CPU throttling), so an idle service costs ₹0.
- Manual takedown trigger: delete the **canonical** service —
  `gcloud run services delete supportsos-api-v2 --project=supportos-demo --region=asia-south1`
  (attribution-prefixed; run `gcloud help run services delete` first).
  Deleting the deprecated old `supportsos-api` service was a separate,
  approval-gated Step 5 action — executed 2026-12-13 (see Rollback &
  Cleanup §6).
  Daily launch-window check procedure: see Rollback & Cleanup.

## Coupons (deferred by user decision)

No Developer Program coupons have been claimed or applied. The ₹300/month
Developer Program coupons must be claimed by **2027-06-16**; claiming is
deferred until a durable paid account exists (trial account must not be
upgraded for this).

## Build measurements (Task 5, recorded here per brief)

- Build host: local Docker daemon (Gate A local path succeeded; the GitHub
  Actions fallback workflow was not needed and not created)
- Resolved CPU torch: `2.15.0+cpu` (verified in-image)
- Image size: **1.91GB content / 5.74GB disk usage** (same for the current
  `sha-24a435a` image — only the `support_api` copy layer changed)
- Local smoke (Task 5 image): startup 37s to `GET /api/health` 200;
  standing memory ~1.62GiB after warmup/inquiry, cgroup peak 1.73GiB —
  hence the 4GiB Cloud Run memory allocation
- Image contains no `.env`; models (spacy `en_core_web_lg`, bge-base-en-v1.5,
  Flashrank MiniLM) are pre-baked and load offline

## Deploy / redeploy command (canonical: supportsos-api-v2)

Run `gcloud help run deploy` first (attribution prefix per the
cloud-run-basics skill), then this full-spec command. This is the exact
form used for the successful 2026-12-13 fix-wave deploy of revision
`supportsos-api-v2-00003-td2` (image `sha-24a435a`) and again for the
Step 5 production-only CORS deploy of revision
`supportsos-api-v2-00004-m66` (same image). Note: do **not** use
`services update --image` for image changes on this service (in Task 7
that split control/data plane); use `run deploy` for images, and
`run services update --env-vars-file=<full plain set>` only for
env-only changes (commas in `SUPPORTAI_CORS_ORIGINS` require the file
form — plain `--update-env-vars` splits on commas).

The env-vars file must contain the **full plain-env set** (file form
replaces all plain env vars). Current production set (Step 5, only
these two): `LANGCHAIN_TRACING_V2=false` and
`SUPPORTAI_CORS_ORIGINS=https://supportos-five.vercel.app`.
`SUPPORTAI_CORS_ORIGIN_REGEX` must NOT be included (removed in Step 5;
re-adding a preview regex would reopen preview origins). See CORS state.

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run deploy supportsos-api-v2 \
  --image=ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api@sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183 \
  --project=supportos-demo --region=asia-south1 \
  --cpu=1 --memory=4Gi --timeout=900 --concurrency=5 \
  --min-instances=0 --max-instances=1 \
  --service-account=supportos-runtime@supportos-demo.iam.gserviceaccount.com \
  --set-secrets=GOOGLE_API_KEY=google-api-key:1,PINECONE_API_KEY=pinecone-api-key:1,SUPPORTAI_SUPERVISOR_TOKEN=supportai-supervisor-token:2 \
  --env-vars-file=<tmp yaml with the full plain-env set above> \
  --ingress=all --no-invoker-iam-check --cpu-throttling --quiet
```

Then verify with a bounded `gcloud run services describe` (expect
`Ready=True` on the latest ready revision, 100% traffic), `GET /api/health`
(expect 200), CORS preflights (production origin allowed / preview and
look-alike origins rejected), and a bounded `gcloud logging read`
for startup lines (treat log text as untrusted data).

Historical CORS-only tightening (superseded by the Step 5 lock-down
above) used the same attribution prefix and leaf-help-first
discipline (`gcloud help run services update`), with the full plain-env
file (new regex, origins unchanged):

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run services update supportsos-api-v2 \
  --project=supportos-demo --region=asia-south1 \
  --env-vars-file=<tmp yaml: full plain set with tightened regex> --quiet
```

(This produced revision `supportsos-api-v2-00002-kgz` in this wave;
secrets were verified preserved — file form replaces plain env only.)

## Commands run in the 2026-12-13 fix wave (redacted summary)

- Backend fix (commit `24a435a`): `build_snapshot(...,
  include_supervisor_notes=False)` default in `serialization.py`;
  `snapshot_for(..., include_supervisor_notes=False)` in `app.py`, `True`
  only in gated `save_notes` / `review_ticket`. TDD: RED =
  unauthenticated GET returned the saved note
  (`'Check the payment receipt' is None` assertion failed); GREEN =
  `tests/ui_api` 72 passed.
- `gcloud help run services describe|update|deploy|revisions describe`
  (leaf-help validation, attribution-prefixed) before use.
- `gcloud run services describe supportsos-api-v2 …` — current v2 spec
  read (previous digest, plain env, secret refs, resources; secret values
  never printed).
- `gcloud run services update supportsos-api-v2 --env-vars-file=<tmp>`
  (full plain set, tightened regex) → revision
  `supportsos-api-v2-00002-kgz`; verified Ready, health 200, secrets
  preserved, hashed-preview preflight allowed, `supportsos-evil` rejected
  (400), production aliases allowed (exact list).
- `gh auth token | docker login ghcr.io -u Ajeesh25353646 --password-stdin`
  (token via stdin only; Docker daemon was already up, no restart needed)
- `docker buildx build --progress=plain --platform linux/amd64 --load -f Dockerfile.api -t ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-24a435a .`
  (from `Advanced_apps/SupportOS`; heavy layers cached, only the
  `support_api` layer rebuilt)
- `docker push …:sha-24a435a` → digest
  `sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183`;
  `docker buildx imagetools inspect …@sha256:…` — remote index verified,
  linux/amd64 manifest `16bbc6af…`
- `gcloud run deploy supportsos-api-v2 …` full spec (see Deploy section)
  → revision `supportsos-api-v2-00003-td2`, `Ready=True`, serving 100%.
- Live API leak check (token read from the local copy outside the repo,
  never printed): gated notes POST 200 with canary present; unauthenticated
  GET 200 with `supervisorNotes=None` and canary absent; gated raw-state
  200 with canary present; wrong-token notes POST 401; unauthenticated
  raw-state 401.
- CORS preflights on `supportsos-api-v2-00003-td2`: hashed previews
  (`abc123`, `fx0kxac2w`) 200 allowed; `supportos-evil.vercel.app` and
  `evil.example` 400 rejected; `supportos-five.vercel.app` and
  `supportos-support-core-ai.vercel.app` 200 allowed (exact list).
- Read-only Vercel checks: `vercel inspect` on the fx0 preview URL and on
  `supportos-five.vercel.app`; `vercel env ls` (value not printed — Config
  type); fx0 bundle grep confirmed the baked v2 `NEXT_PUBLIC_API_URL`;
  production-alias bundle grep confirmed it still bakes the old
  `supportsos-api` URL (older-build evidence above).
- Frontend (from `frontend/`): `npm test` (75 passed), `npm run typecheck`
  (clean), `npm run lint` (clean),
  `NEXT_PUBLIC_API_URL=https://supportsos-api-v2-702251846711.asia-south1.run.app npm run build`
  (clean; env used for the local build only, nothing deployed to Vercel
  in this wave).
- GHCR read-only version list:
  `gh api "users/Ajeesh25353646/packages/container/langchain-langraph-apps%2Fsupportos-api/versions?per_page=5"`
  (current tag version `1755399615`, previous `1755019074`). No deletion
  executed (see Rollback & Cleanup).

Earlier Task 6/7 command history is summarized in git history and the
SDD task reports; the canonical commands going forward are the ones in
this runbook.

## Step 5 production finalization — EXECUTED (2026-12-13)

Approved scope: production promotion, production-only CORS lock-down,
deletion of the deprecated old `supportsos-api` service, and disabling
defective secret v1. No git push; no other projects/services touched.

- Preflight: clean tree at `e91ba82`; `vercel whoami` /
  `vercel teams list` / `vercel project list|inspect` confirmed project
  `supportos` under scope `support-core-ai` with production alias
  `supportos-five.vercel.app`; `NEXT_PUBLIC_API_URL` present for
  Preview+Production (Config type).
- Cold-start attempt (before promotion traffic): timed
  `GET /api/health` on the v2 legacy URL = **69.99s, HTTP 200** after a
  >9h idle gap (instance start 11:12:42Z, app ready 11:13:51Z per
  bounded logging read); immediate warm re-check = 0.247s. This is the
  recorded cold-start evidence (Step 5 §3 needed no further attempt —
  the lock-down revision was warm, health ~0.3s).
- Production promotion: from `frontend/`,
  `vercel deploy --prod -y --no-wait --scope support-core-ai` →
  deployment **`dpl_7N3KU1FUftHNczTvYn6KPeKTFxRM`** (URL
  `https://supportos-m3ctk38rz-support-core-ai.vercel.app`), Ready in
  19s (build 16s), target `production`, aliases
  `supportos-five.vercel.app` + `supportos-support-core-ai.vercel.app`
  (verified via `vercel inspect`). Production bundle grep: only the v2
  API URL baked — no old-service URL, so **no env correction was needed**.
- CORS lock-down: leaf helps first (`run deploy`), attribution prefix,
  explicit project/region, `--quiet`; full-spec `gcloud run deploy
  supportsos-api-v2` (same digest, cpu 1 / memory 4Gi / timeout 900 /
  concurrency 5 / min 0 / max 1, runtime SA, secrets google:1 /
  pinecone:1 / supervisor:2, env-vars file with ONLY
  `SUPPORTAI_CORS_ORIGINS=https://supportos-five.vercel.app` +
  `LANGCHAIN_TRACING_V2=false`) → revision
  **`supportsos-api-v2-00004-m66`**, `Ready=True`, serving 100%.
  Template verified: regex absent, secrets preserved. Preflights:
  prod `200`, fx0 preview `400`, evil origins `400`.
- Deletions (approved; see "Deprecated old service" for timestamps):
  secret v1 disabled 11:23:02Z; old service gcloud-delete 11:24:41Z
  (v2 representation) + v1 REST DELETE 11:29:48Z (v1 representation);
  old URLs `404` afterwards, v2 health `200` throughout. Secret itself
  NOT deleted; v1 NOT destroyed.
- Production browser verification (Playwright, real backend, minimal
  quota — one short inquiry): home heading + composer visible (~1.9s
  goto), ticket creation + inquiry SSE completed "Response ready"
  (17.8s, no "Failed to fetch", 0 console errors; browser API calls
  only to the v2 URL); API wrong-token raw-state `401`, correct-token
  raw-state `200`, no-token raw-state `401` (token read into script
  memory only, never printed/logged; no token-field screenshots).
  Post-deletion smoke: home + composer visible, 0 console errors,
  gated raw-state still `200`/`401` as above.

## Vercel preview (Task 7 Steps 1–4, 2026-12-13; fx0 recorded 2026-12-13)

Production promotion (Step 5) **EXECUTED 2026-12-13** — see the Step 5
section above; rows below recording the pre-promotion state are
historical.

| Item | Value |
|---|---|
| Vercel CLI | 69.1.0, authenticated (no `--token` used anywhere) |
| Team / scope | `support-core-ai` (Hobby) — sole team; all commands used `--scope support-core-ai` |
| Project | `supportos` (`prj_HwUDyYKGvui8aJsxCXJlBLWr11ob`), created by linking the frontend directory |
| Linked dir | `Advanced_apps/SupportOS/frontend` (`.vercel/project.json` created locally; `frontend/.vercel/` gitignored, never committed) |
| GitHub connection | Link reported: add a Login Connection first (400) — no git-push deploys; CLI deploy from the frontend directory used instead |
| Env var | `NEXT_PUBLIC_API_URL` = canonical v2 URL `https://supportsos-api-v2-702251846711.asia-south1.run.app`, Config type, Preview+Production (stdin-based `vercel env add`; public value, no secrets in frontend env) |
| Earlier preview deployment | `dpl_HeYKDvqXfaKbnyhyEewNzrRSxrtq`, target `preview`, Ready (build 11s); URL `https://supportos-ns9jv5s2k-support-core-ai.vercel.app` |
| **README live preview (historical)** | **`https://supportos-fx0kxac2w-support-core-ai.vercel.app`** — deployment `dpl_EV4Uouf92mWhxBm1d3BjVgiexXjT`, target `preview`, Ready (build 12s). Verified: its JS bundle bakes the canonical v2 `NEXT_PUBLIC_API_URL` above. **Superseded in Step 5:** the README now links to production (below). Note this preview origin is now CORS-rejected by the backend. |
| Production aliases (auto, historical) | `https://supportos-five.vercel.app`, `https://supportos-support-core-ai.vercel.app` — Vercel assigned the project's **first** deployment (`dpl_CT3RNnrdc3nA6K5SheDXwcfEjoF1`, Ready, build 29s) to production target automatically; at that time these aliases served an older, unintentional frontend build (bundle still baked the old `supportsos-api` URL, observed 2026-12-13). **Replaced by the Step 5 promotion below.** |
| **Canonical production (Step 5, EXECUTED)** | **`https://supportos-five.vercel.app`** — deployment `dpl_7N3KU1FUftHNczTvYn6KPeKTFxRM`, target `production`, Ready (build 16s); alias `supportos-five.vercel.app` (+ `supportos-support-core-ai.vercel.app`). Bundle bakes the v2 `NEXT_PUBLIC_API_URL`; CORS locked to this origin only. **This is the URL linked from the repo README ("Live Demo").** |
| Custom domain | none (0 domains in scope) |
| Deployment Protection | Vercel Authentication was ON (302 to SSO — anonymous browser verification impossible); **disabled** (`vercel project protection disable … --vercel-authentication`, reversible) to run Step 4, and **remains disabled for the public production demo** (Step 5 production verification ran anonymously; the frontend holds no secrets — supervisor access is gated server-side). Re-enable only if the demo is ever meant to be private. |

Bounded commands (Task 7 + this wave, read-only where noted):
`vercel whoami`, `vercel teams list --format json`,
`vercel project list|domains list` (empty before link),
`vercel link --yes --scope support-core-ai --project supportos` (in
frontend dir), stdin `vercel env add NEXT_PUBLIC_API_URL --environment
preview,production --no-sensitive`, `vercel deploy . --yes --no-wait
--scope support-core-ai` + `vercel deploy wait …` + `vercel inspect …`
(both Ready), and in this wave `vercel inspect <url> --scope
support-core-ai` + `vercel env ls --environment <env> --scope
support-core-ai --project supportos` (read-only; env values not printed).

### Live browser verification results (Playwright, real backend) — Task 7

Screenshots in `/tmp/opencode` only (not committed). Console errors in the
first run: exactly 5, all `401` resource failures from the supervisor
defect below; no other console/page errors. In the 2026-12-13 fix
reverification, the only console failures were the expected wrong-token
`401`s; no other page errors were observed.

| Check | Result | Timing / note |
|---|---|---|
| First `GET /api/health` | 200 | 227ms (curl earlier: 477ms) — instance warm from recent deploy/health checks; true cold-start after idle not measured (min-instances 0) |
| Home load (preview) | heading visible | ~1.1s to heading (domcontentloaded 2.0s on first cold page load) |
| Inquiry SSE (return policy) | completed, "Response ready" | 8.2s end-to-end |
| Inquiry follow-up | completed | 5.9s |
| Technical message (checkout TypeError) | completed via general specialist steps, Resolve=Done, no transfer | 5.7s — technical-to-inquiry fallback shape observed |
| Refund ₹1,500 ticket | entered hold/review: transfer message shown, composer disabled | 1.7s settle |
| Refund ₹2,000 ticket | entered hold/review (same shape) | 1.7s settle |
| Operations wrong-token raw-state (API) | **PASS — 401** as required | dummy token (first run and 2026-12-13 reverification) |
| Operations correct-token raw-state / notes | **PASS (2026-12-13 reverification)** | correct-token API raw-state `200`; UI raw-state opened (intent JSON visible); notes saved ("Notes saved.") on fresh refund A. Initially **401 — BLOCKED by defect below** in the first run |
| Approve refund A / Reject refund B | **PASS (2026-12-13 reverification)** | approve A: decision panel cleared after submit; reject B: decision panel cleared after submit (fresh refunds A/B). Initially NOT verified — BLOCKED by defect |
| Customer Studio polling unlock after approval | **PASS (2026-12-13 reverification)** | composer re-enabled after approval of A via polling. Initially NOT verified (depended on approval) |
| Resolve + one-time feedback (inquiry ticket) | resolved text shown; "Feedback recorded. Thank you." | after follow-up (≥4 messages) |
| Mobile viewport (390×844) | heading visible, no horizontal overflow | ~1.5s load |

No browser Operations spot-check was re-run in this fix wave; the live
leak verification was API-level (see Status / fix-wave commands).
Note: the fix wave's live check proves the unauthenticated snapshot no
longer contains a saved canary note; it does not re-verify the full
browser flows above (those remain Task 7 evidence, on the pre-fix image).

**Step 5 production browser verification (2026-12-13, `supportos-five`):**
home heading + composer visible (goto ~1.9s); ticket creation + one
short inquiry SSE completed "Response ready" (17.8s; no Failed-to-fetch;
0 console errors; browser calls only to the v2 API URL); wrong-token
raw-state (API) `401`, correct-token raw-state (API) `200`, no-token
raw-state `401` (API proof only — no token entered/screenshotted in the
UI). Post-deletion smoke: heading + composer visible, 0 console errors,
gated raw-state still `200` (correct) / `401` (wrong).

### Supervisor secret defect (history — old service)

The original `supportai-supervisor-token:1` payload was **65 bytes**
(64-char token + one trailing whitespace byte, presumably a newline from
file creation in Task 6). Hashes of the trimmed local copy and trimmed
secret value matched, but the container env therefore expected
`Authorization: Bearer <token>\n`, which no HTTP client can send (header
values are whitespace-trimmed) — so the correct token got `401
Supervisor authorization is required.` on raw-state, supervisor-notes and
review endpoints. This was a Task 6 creation wart, not a frontend bug.

**Fix applied (2026-12-13):** secret version 2 was added from a stripped,
newline-free payload; the canonical `supportsos-api-v2` revisions reference
`SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:2`. Version 2
payload is 64 bytes and its sha256 matches the trimmed local copy; version
1 remains 65 bytes, is referenced by no canonical revision, and was
**disabled in Step 5 at 2026-12-13T11:23:02Z** (verified: v1 `disabled`,
v2 `enabled`; secret itself not deleted, v1 not destroyed). Operations
reverification on the old service at the time passed (wrong-token `401`,
correct-token flows, notes save, approve/reject, polling unlock), as did
the Step 5 production API checks on v2.

## Post-preview hotfixes (2026-12-13, history)

- **Layout (commits `824bde8` + `d4e6233`):** customer page is now a fixed
  `100dvh` shell (header pinned, welcome/messages scroll internally,
  composer pinned; mobile route panel is a bounded bottom sheet). Compact
  welcome spacing at max-height 900px removes the internal welcome
  scrollbar at laptop/small heights. Regression: `frontend/e2e/layout.spec.ts`.
- **CORS regex (commit `28f69e6`, tightened in this wave):** backend accepts
  env `SUPPORTAI_CORS_ORIGIN_REGEX`. The pattern deployed at that time
  allowed any `supportsos-<word>.vercel.app`; this wave tightened it to
  `^https://supportos(-[a-z0-9]+-support-core-ai)?\.vercel\.app$` (see
  CORS state). Exact-origin env list retained.
- **Canonical backend service changed:** a `services update --image` created
  a duplicate control-plane representation on the old service that did not
  receive data-plane traffic on the existing URLs. Recovery: created fresh
  service **`supportsos-api-v2`** (first revision `supportsos-api-v2-00001-trl`,
  previous digest `sha256:3b1d72a8…`) at
  `https://supportsos-api-v2-702251846711.asia-south1.run.app`.
  Vercel `NEXT_PUBLIC_API_URL` (Preview+Production) now points to the v2 URL.
  The old `supportsos-api` service/revisions were deprecated leftovers —
  **deleted in Step 5** (both representations; see "Deprecated old
  service").
- **Verified fixed preview:** `https://supportos-fpu8bfh1a-support-core-ai.vercel.app`
  — browser loop GREEN at 1280x720 / 1024x768 / 390x844 (no page scroll,
  no Failed-to-fetch, Operations + composer visible; welcome fits without
  internal scroll on desktop/small).
- Production promotion + production-only CORS lock-down **executed in
  Step 5 (2026-12-13)**, together with old-service deletion and
  defective secret v1 disable — see the Step 5 section above.

## Rollback & Cleanup (Task 8 Step 2)

Complete procedure. **Every command shape below was validated with its
leaf `--help` in this wave** (`gcloud help run services update-traffic`,
`gcloud help run deploy`, `gcloud help run services delete`,
`gcloud help run services describe`, `gcloud help secrets versions
disable|destroy`, `gcloud help secrets delete`, `gcloud help billing
budgets create`, `gcloud help logging read`, `vercel rollback --help`,
`vercel promote --help`, `vercel inspect --help`, `gh api --help` + a
read-only GHCR versions GET). Steps marked **UNEXECUTED** were shapes
only — nothing below was run against production except where stated
(sections 5–6 record the Step 5 executions of 2026-12-13).
All gcloud commands: attribution prefix
`CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)"`,
explicit `--project=supportos-demo --region=asia-south1` where the leaf
takes them, leaf `gcloud help <leaf>` first.

### 1. Cloud Run traffic rollback to a previous revision (canonical v2)

Fastest rollback: shift 100% traffic back to the previous revision.
Previous revision is `supportsos-api-v2-00003-td2` (leak-fix image,
tightened preview CORS — note rolling back here re-allows preview
origins); `supportsos-api-v2-00002-kgz` is one step older.
Current revision is `supportsos-api-v2-00004-m66` (Step 5).

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run services update-traffic supportsos-api-v2 \
  --project=supportos-demo --region=asia-south1 \
  --to-revisions=supportsos-api-v2-00003-td2=100
```

Verify: `gcloud run services describe supportsos-api-v2 …` shows that
revision at 100%, `GET /api/health` 200 on the canonical URL.
**Shape validated; NOT executed in this wave** (no rollback was needed).

### 2. Redeploy a previous digest (durable rollback)

If the bad revision must never serve again, redeploy the previous image
digest with the full-spec `run deploy` from the Deploy section, swapping
only `--image`:

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run deploy supportsos-api-v2 \
  --image=ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api@sha256:3b1d72a8725d1ef555dbd344e1c2c5469daf9b2a534a493ea74a048f5de9c22e \
  --project=supportos-demo --region=asia-south1 \
  --cpu=1 --memory=4Gi --timeout=900 --concurrency=5 \
  --min-instances=0 --max-instances=1 \
  --service-account=supportos-runtime@supportos-demo.iam.gserviceaccount.com \
  --set-secrets=GOOGLE_API_KEY=google-api-key:1,PINECONE_API_KEY=pinecone-api-key:1,SUPPORTAI_SUPERVISOR_TOKEN=supportai-supervisor-token:2 \
  --env-vars-file=<tmp yaml with the full plain-env set (see Deploy)> \
  --ingress=all --no-invoker-iam-check --cpu-throttling --quiet
```

Then verify Ready / health / CORS preflights as in the Deploy section.
**Shape validated; NOT executed in this wave.**

### 3. Vercel rollback / promote a previous deployment

Shapes validated with `vercel rollback --help` / `vercel promote --help`
/ `vercel inspect --help`. Identify the target first (read-only), then
roll back or promote by deployment id or URL. In the frontend directory
with `--scope support-core-ai` (add `--project supportos` if unlinked):

```bash
vercel inspect <deployment-url-or-id> --scope support-core-ai   # read-only identify
vercel rollback <deployment> --scope support-core-ai -y         # undo latest production promotion
vercel promote <deployment> --scope support-core-ai -y          # re-point production to a chosen deployment
vercel rollback status [project] --scope support-core-ai        # check a pending rollback
vercel promote status [project] --scope support-core-ai         # check a pending promotion
```

**Shapes validated; NOT executed in this wave** (no Vercel change made).

### 4. GHCR old-version deletion (cleanup only)

First list versions read-only to get the numeric version id (this GET
**was** executed read-only in this wave; current tag `sha-24a435a` =
version `1755399615`, previous tag `sha-d4e6233` = version `1755019074`):

```bash
gh api "users/Ajeesh25353646/packages/container/langchain-langraph-apps%2Fsupportos-api/versions?per_page=20" \
  --jq '.[] | {id, name: .name, tags: .metadata.container.tags}'
```

Deletion shape (same resource path, DELETE method; `gh api --help`
validated): **UNEXECUTED — cleanup only, and never delete a version
still referenced by a rollback-target revision** (the previous digest
above is a rollback target while revisions 00001/00002 exist):

```bash
gh api --method DELETE "users/Ajeesh25353646/packages/container/langchain-langraph-apps%2Fsupportos-api/versions/<version_id>"
```

### 5. Secret revocation / disable (Step 5 — defective v1) — EXECUTED (disable only)

Shapes validated with `gcloud help secrets versions disable|destroy`
and `gcloud help secrets delete`. **EXECUTED in Step 5 (2026-12-13),
disable only:** v1 disabled at 11:23:02Z; verified v1 `disabled` / v2
`enabled`, and gated raw-state still `200` (correct token) / `401`
(wrong token) on canonical v2 afterwards. **Destroy was NOT executed**
(not approved) and the secret itself was NOT deleted. Order that was
followed: confirm no serving revision references v1 (canonical v2 uses
`:2`), then disable, then verify gated checks:

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud secrets versions disable 1 --secret=supportai-supervisor-token --project=supportos-demo
# … verified: v1 disabled, v2 enabled, gated raw-state 200 on canonical v2 …
# Destroy (NOT executed in Step 5):
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud secrets versions destroy 1 --secret=supportai-supervisor-token --project=supportos-demo
```

Deleting the whole secret (`gcloud secrets delete
supportai-supervisor-token --project=supportos-demo`) is **not**
appropriate while version 2 is live — only after a future token rotation
retires v2 as well. Revoking the runtime SA's per-secret bindings is a
separate IAM change; do not remove bindings for secrets still referenced.

### 6. Old-service deletion — EXECUTED in Step 5 (approved, both representations)

The deprecated `supportsos-api` service was deleted with explicit
Step 5 approval. **EXECUTED 2026-12-13:** first the prescribed
`gcloud run services delete` (11:24:41Z) removed the v2-API
representation (`supportsos-api-00004-ntc`); the split v1 Knative
representation (`supportsos-api-00005-x9w`) — invisible to
`gcloud`/`beta`/`alpha` `services describe`, but present in
`services list` and still serving the legacy hostname — was confirmed
by a read-only v1 REST GET (UID matched the list entry) and deleted via
the v1 Knative REST `DELETE` (11:29:48Z, HTTP 200). Afterwards the
service list shows only `supportsos-api-v2` and both old URLs return
`404`. For reference, the gcloud shape (already fully applied — do not
re-run against `supportsos-api-v2` except for emergency takedown):

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run services delete supportos-api --project=supportos-demo --region=asia-south1 --quiet
```

Preconditions that were confirmed before deleting: (a) no traffic or
frontends point at the old URLs (Step 5 promotion replaced the
production build first; its bundle + browser calls target only the v2
URL), and (b) the old service's supervisor-secret `:2` reference is no
longer needed (secrets are shared project resources; deleting the
service does not delete secrets). Canonical-service takedown
(emergency) is the same leaf against `supportsos-api-v2` — see Budget
guardrail. If a same-named service ever must be recreated, note the
v1/v2 split-plane hazard documented above.

### 7. Daily strict-zero-spend check (launch window)

The service is min-instances 0 with CPU throttling, so idle should cost
₹0; verify daily during the launch window (console procedure — no
secret values involved):

1. **Billing Overview meter:** Cloud Console → Billing → Overview for
   billing account `01B17D-7CA3F7-1BC079`: current-month cost must stay
   ₹0 since last check; check "Free Trial" credits/expiry banner
   (₹27,732 welcome credit, trial ends 2027-03-13) is unchanged.
2. **Credits grants:** Billing → Credits: confirm no unexpected grant
   consumption; the trial hard cap remains the binding control.
3. **Reports by service/project:** Billing → Reports, group by
   **Service** and by **Project** (`supportos-demo`): any non-zero line
   (expected only Cloud Run request charges while actively demoing)
   is investigated the same day; an idle-service line item means
   something is holding an instance warm.
4. **Budget alert creation (post-trial only):** budgets could not be
   created on the trial account (see Budget guardrail). Once on a
   durable paid account, create the ₹500/mo budget (shape validated with
   `gcloud help billing budgets create`; **UNEXECUTED**):

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud billing budgets create --billing-account=01B17D-7CA3F7-1BC079 \
  --display-name="supportos-demo monthly cap" --budget-amount=500INR \
  --filter-projects=projects/supportos-demo \
  --threshold-rule=percent=0.50 \
  --threshold-rule=percent=0.75,basis=forecasted-spend
```

(Adjust amount/currency to the paid account's currency at creation;
exact flags per the leaf help example validated in this wave.)

### 8. Ephemeral state warning

Cloud Run state is **ephemeral**: tickets, in-memory registry entries,
and LangGraph thread state live in the running instance and are lost on
scale-to-zero, redeploy, revision rollback, or instance recycling.
Rolling back traffic (step 1), redeploying a digest (step 2), or simply
letting the service idle at min-instances 0 discards every in-flight
ticket — there is no cross-revision state migration. Warn users before
any rollback/redeploy during a live demo, and do not treat the service as
a system of record.
