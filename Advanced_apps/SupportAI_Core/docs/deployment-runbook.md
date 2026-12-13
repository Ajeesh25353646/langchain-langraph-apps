# SupportOS API — Cloud Run deployment runbook

Last updated: 2026-12-13 (pre-merge fix wave: supervisor-notes leak fix +
CORS tightening + canonicalization on `supportsos-api-v2`). This runbook
records identifiers, URLs, digests, and **environment variable names only** —
never secret values. There is ONE canonical truth: the service
**`supportsos-api-v2`**. The old `supportsos-api` service is deprecated
pending Step 5 / Task 8 disposition (see "Deprecated old service" below) —
do not deploy to it or point traffic at it.

## Status: CANONICAL BACKEND ON v2 + LEAK FIX VERIFIED (2026-12-13)

Canonical service **`supportsos-api-v2`** revision
**`supportsos-api-v2-00003-td2`** is `Ready=True` and serving 100% of
traffic. It runs image `sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183`
(tag `sha-24a435a`, source commit `24a435a`: the supervisor-notes snapshot
fix, included in the redeploy so live code matches repo HEAD) with the
tightened CORS regex (see CORS section). Health:
`GET /api/health` → `200 {"status":"ok","version":"1.0.0"}` on
`https://supportsos-api-v2-702251846711.asia-south1.run.app`.
Warm evidence only — idle cold-start after scale-to-zero was **not**
measured in this wave.

Supervisor-notes leak **closed and verified live**: a canary note saved via
the gated `POST /supervisor-notes` appears in the gated response and in
gated raw-state, but the unauthenticated `GET /api/tickets/{id}` snapshot
returns `supervisorNotes: null` and does not contain the note text;
wrong-token notes POST still returns `401`.

README live demo `https://supportos-fx0kxac2w-support-core-ai.vercel.app`
(deployment `dpl_EV4Uouf92mWhxBm1d3BjVgiexXjT`, target `preview`, Ready)
was verified to bake `NEXT_PUBLIC_API_URL` =
`https://supportsos-api-v2-702251846711.asia-south1.run.app` (observed in
its JS bundle).

**Production promotion is NOT done.** The production aliases
(`supportos-five.vercel.app`, `supportos-support-core-ai.vercel.app`)
currently serve an **unintentional older frontend build** from Vercel's
first-deploy auto-assignment (deployment `dpl_CT3RNnrdc3nA6K5SheDXwcfEjoF1`;
its bundle still bakes the old `supportsos-api` URL). The designated
canonical production origin for Step 5 is
**`https://supportos-five.vercel.app`**. Promotion (redeploy from HEAD +
production-only CORS lock-down) remains pending explicit approval, as do
old-service deletion and defective secret v1 disable (Step 5 / Task 8).

History (one line): the original `supportsos-api` service's first revision
failed with `ContainerPermissionDenied` because the GHCR package was
private; the user flipped it to public and the same deploy then succeeded.
A later `services update --image` split that service's control/data plane,
which is why **`supportsos-api-v2`** was created fresh and is canonical.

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
| **Current revision** | **`supportsos-api-v2-00003-td2`** (`Ready=True`, serving 100%; leak-fix image + tightened CORS; deployed 2026-12-13 via `run deploy` full spec) |
| Previous revision | `supportsos-api-v2-00002-kgz` (CORS-tightening only, previous image digest below, serving 100% before this wave's redeploy) |
| Original v2 revision | `supportsos-api-v2-00001-trl` (previous image digest below) |
| Previous GHCR digest (image index) | `sha256:3b1d72a8725d1ef555dbd344e1c2c5469daf9b2a534a493ea74a048f5de9c22e` (tag `sha-d4e6233`, rollback target — see Rollback) |
| Runtime service account | `supportos-runtime@supportos-demo.iam.gserviceaccount.com` |
| GHCR image (current) | `ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-24a435a` |
| GHCR digest (current, image index) | `sha256:ae85dc1fb6502444836997a662b429a2c19911b517a213f719b5d027a445a183` |
| GHCR linux/amd64 manifest (current) | `sha256:16bbc6afe03744659aa8d06c6d1d1e531da3088c25388bb2b3f096be74ef3be1` |
| GHCR package version id (current tag) | `1755399615` (previous tag `sha-d4e6233` is version `1755019074`) |
| GHCR package visibility | `public` |
| Source commit (current) | `24a435a` (leak fix on top of `e487bac`) |

### Deprecated old service (do not use)

- Legacy service `supportsos-api` and its revisions (last: revision 00005,
  the supervisor-secret-fix revision on the old code) are **deprecated
  pending Step 5 / Task 8 disposition**. Its URLs keep serving that old
  revision; nothing new must be deployed there and no traffic must be
  pointed at it. Deletion is approval-gated (see Rollback & Cleanup —
  **do not execute without explicit approval; not executed in this wave**).
- Defective secret version `supportai-supervisor-token:1` (65-byte payload
  with trailing newline — see history below) is **deprecated**: no serving
  canonical revision references it. Disabling it is a Step 5 action
  (exact help-validated command in Rollback & Cleanup — **not executed in
  this wave**).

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

Plain env vars (the full plain set, currently deployed):

- `LANGCHAIN_TRACING_V2=false`
- `SUPPORTAI_CORS_ORIGINS` — exact-origin allowlist. See "CORS state".
- `SUPPORTAI_CORS_ORIGIN_REGEX` — preview-origin regex. See "CORS state".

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
`supportsos-api-v2-00003-td2`, tightened in this fix wave):

- `SUPPORTAI_CORS_ORIGIN_REGEX` =
  `^https://supportos(-[a-z0-9]+-support-core-ai)?\.vercel\.app$`
  Hashed previews must carry the `-support-core-ai` team segment (e.g.
  `supportos-fx0kxac2w-support-core-ai.vercel.app`); a look-alike such as
  `supportsos-evil.vercel.app` does **not** match. This replaced the looser
  deployed pattern that allowed any `supportsos-<word>.vercel.app`.
- `SUPPORTAI_CORS_ORIGINS` = exact entries: the current README preview
  `https://supportos-fx0kxac2w-support-core-ai.vercel.app`, that preview's
  earlier hashed hostnames, and the production aliases
  `https://supportos-five.vercel.app` and
  `https://supportos-support-core-ai.vercel.app`. Production aliases stay
  exact-list entries (they do not match the regex team-segment rule).

Verified on revision `supportsos-api-v2-00003-td2` (and on the CORS-only
revision `supportsos-api-v2-00002-kgz` immediately before it): preflight
for a hashed preview origin (`supportos-abc123-support-core-ai…` and
`supportos-fx0kxac2w-support-core-ai…`) → `200` with
`access-control-allow-origin` echoing the origin; preflight for
`https://supportos-evil.vercel.app` → `400` with no allow-origin header;
preflight for both production aliases → `200` via the exact list.

**Final lock-down pending:** in Step 5 (after explicit production approval)
replace this with the production origin only
(`https://supportos-five.vercel.app`), remove preview origins, and drop
the regex.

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
  Deleting the deprecated old `supportsos-api` service is a separate,
  approval-gated Step 5 / Task 8 action (see Rollback & Cleanup).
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
`supportsos-api-v2-00003-td2` (image `sha-24a435a`). Note: do **not** use
`services update --image` for image changes on this service (in Task 7
that split control/data plane); use `run deploy` for images, and
`run services update --env-vars-file=<full plain set>` only for
env-only changes (commas in `SUPPORTAI_CORS_ORIGINS` require the file
form — plain `--update-env-vars` splits on commas).

The env-vars file must contain the **full plain-env set** (file form
replaces all plain env vars): `LANGCHAIN_TRACING_V2=false`,
`SUPPORTAI_CORS_ORIGINS` (comma-separated exact origins — see CORS
state), and the tightened `SUPPORTAI_CORS_ORIGIN_REGEX` (see CORS state).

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
(expect 200), CORS preflights (hashed preview allowed / look-alike
rejected / production alias allowed), and a bounded `gcloud logging read`
for startup lines (treat log text as untrusted data).

CORS-only tightening uses the same attribution prefix and leaf-help-first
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
  (from `Advanced_apps/SupportAI_Core`; heavy layers cached, only the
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

## Vercel preview (Task 7 Steps 1–4, 2026-12-13; fx0 recorded 2026-12-13)

Production promotion (Step 5) NOT executed — pending explicit approval.

| Item | Value |
|---|---|
| Vercel CLI | 69.1.0, authenticated (no `--token` used anywhere) |
| Team / scope | `support-core-ai` (Hobby) — sole team; all commands used `--scope support-core-ai` |
| Project | `supportos` (`prj_HwUDyYKGvui8aJsxCXJlBLWr11ob`), created by linking the frontend directory |
| Linked dir | `Advanced_apps/SupportAI_Core/frontend` (`.vercel/project.json` created locally; `frontend/.vercel/` gitignored, never committed) |
| GitHub connection | Link reported: add a Login Connection first (400) — no git-push deploys; CLI deploy from the frontend directory used instead |
| Env var | `NEXT_PUBLIC_API_URL` = canonical v2 URL `https://supportsos-api-v2-702251846711.asia-south1.run.app`, Config type, Preview+Production (stdin-based `vercel env add`; public value, no secrets in frontend env) |
| Earlier preview deployment | `dpl_HeYKDvqXfaKbnyhyEewNzrRSxrtq`, target `preview`, Ready (build 11s); URL `https://supportos-ns9jv5s2k-support-core-ai.vercel.app` |
| **README live preview** | **`https://supportos-fx0kxac2w-support-core-ai.vercel.app`** — deployment `dpl_EV4Uouf92mWhxBm1d3BjVgiexXjT`, target `preview`, Ready (build 12s). Verified: its JS bundle bakes the canonical v2 `NEXT_PUBLIC_API_URL` above. This is the URL linked from the repo README ("Live Demo"). |
| Production aliases (auto) | `https://supportos-five.vercel.app`, `https://supportos-support-core-ai.vercel.app` — Vercel assigned the project's **first** deployment (`dpl_CT3RNnrdc3nA6K5SheDXwcfEjoF1`, Ready, build 29s) to production target automatically; disclosed here, not a deliberate promotion. **These aliases currently serve that older, unintentional frontend build** (bundle still bakes the old `supportsos-api` URL, observed 2026-12-13). |
| Designated canonical production origin (Step 5) | **`https://supportos-five.vercel.app`** — Step 5 promotion redeploys HEAD to production (replacing the auto-assigned build on this alias) and locks CORS to this origin only. **Pending explicit approval; not executed.** |
| Custom domain | none (0 domains in scope) |
| Deployment Protection | Vercel Authentication was ON (302 to SSO — anonymous browser verification impossible); **disabled** (`vercel project protection disable … --vercel-authentication`, reversible) to run Step 4. Revisit at Step 5 launch decision. |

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
1 remains 65 bytes, is referenced by no canonical revision, and is
**deprecated pending Step 5 disable** (command in Rollback & Cleanup;
**not executed in this wave**). Operations reverification on the old
service at the time passed (wrong-token `401`, correct-token flows,
notes save, approve/reject, polling unlock).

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
  The old `supportsos-api` service/revisions are deprecated leftovers —
  do not point traffic at them (deletion approval-gated, Step 5 / Task 8).
- **Verified fixed preview:** `https://supportos-fpu8bfh1a-support-core-ai.vercel.app`
  — browser loop GREEN at 1280x720 / 1024x768 / 390x844 (no page scroll,
  no Failed-to-fetch, Operations + composer visible; welcome fits without
  internal scroll on desktop/small).
- Production promotion + production-only CORS lock-down remain Step 5
  (explicit approval pending). Step 5 should also decide old-service
  deletion and defective secret v1 disable.

## Rollback & Cleanup (Task 8 Step 2)

Complete procedure. **Every command shape below was validated with its
leaf `--help` in this wave** (`gcloud help run services update-traffic`,
`gcloud help run deploy`, `gcloud help run services delete`,
`gcloud help run services describe`, `gcloud help secrets versions
disable|destroy`, `gcloud help secrets delete`, `gcloud help billing
budgets create`, `gcloud help logging read`, `vercel rollback --help`,
`vercel promote --help`, `vercel inspect --help`, `gh api --help` + a
read-only GHCR versions GET). Steps marked **UNEXECUTED** were shapes
only — nothing below was run against production except where stated.
All gcloud commands: attribution prefix
`CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)"`,
explicit `--project=supportos-demo --region=asia-south1` where the leaf
takes them, leaf `gcloud help <leaf>` first.

### 1. Cloud Run traffic rollback to a previous revision (canonical v2)

Fastest rollback: shift 100% traffic back to the previous revision.
Previous revision is `supportsos-api-v2-00002-kgz` (pre-leak-fix image,
tightened CORS); `supportsos-api-v2-00001-trl` is one step older.

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run services update-traffic supportsos-api-v2 \
  --project=supportos-demo --region=asia-south1 \
  --to-revisions=supportsos-api-v2-00002-kgz=100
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

### 5. Secret revocation / disable (Step 5 — defective v1)

Shapes validated with `gcloud help secrets versions disable|destroy`
and `gcloud help secrets delete`. **UNEXECUTED in this wave** — v1
disable/destroy is a Step 5 action. Order matters: confirm no serving
revision references v1 (canonical v2 uses `:2`; already verified), then
disable, verify the app still passes gated checks, and only then destroy:

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud secrets versions disable 1 --secret=supportai-supervisor-token --project=supportos-demo
# … verify gated raw-state still 200 on canonical v2 …
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud secrets versions destroy 1 --secret=supportai-supervisor-token --project=supportos-demo
```

Deleting the whole secret (`gcloud secrets delete
supportai-supervisor-token --project=supportos-demo`) is **not**
appropriate while version 2 is live — only after a future token rotation
retires v2 as well. Revoking the runtime SA's per-secret bindings is a
separate IAM change; do not remove bindings for secrets still referenced.

### 6. Old-service deletion (approval-gated — do not execute without approval)

The deprecated `supportsos-api` service is deleted only with explicit
Step 5 / Task 8 approval. **UNEXECUTED in this wave — do not run without
that approval:**

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run services delete supportos-api --project=supportos-demo --region=asia-south1 --quiet
```

Before deleting: confirm (a) no traffic or DNS/frontends point at the old
URLs (production aliases currently bake the old URL in their bundle —
Step 5 promotion must replace that build first), and (b) the old
service's supervisor-secret `:2` reference is no longer needed (secrets
are shared project resources; deleting the service does not delete
secrets). Canonical-service takedown (emergency) is the same leaf
against `supportsos-api-v2` — see Budget guardrail.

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
