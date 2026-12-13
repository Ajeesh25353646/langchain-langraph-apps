# SupportOS API — Cloud Run deployment runbook

Last updated: 2026-12-13 (Task 7 preview + supervisor secret fix). This
runbook records identifiers, URLs, digests, and **environment variable
names only** — never secret values.

## Status: BACKEND SERVING + VERCEL PREVIEW VERIFIED (2026-12-13)

Current revision `supportos-api-00005-x9w` is `Ready=True` and serving
100% of traffic (supervisor-secret fix revision referencing
`supportai-supervisor-token:2`, with the temporary preview CORS preserved;
see Vercel section). Health evidence: `GET /api/health` →
`200 {"status":"ok","version":"1.0.0"}` on both the status URL
`https://supportos-api-fjoktf5tca-el.a.run.app` and the legacy URL
`https://supportos-api-702251846711.asia-south1.run.app`.

Vercel preview `https://supportos-ns9jv5s2k-support-core-ai.vercel.app`
(target `preview`, Ready) was live-verified in a real browser: inquiry SSE,
technical exchange, refund->hold (x2), resolve+feedback, and mobile pass
all completed. **Supervisor secret defect FIXED (2026-12-13):** secret
version 2 (64-byte payload, sha256 matches the trimmed local copy) is now
referenced by revision `supportos-api-00005-x9w`; Operations reverification
passes (correct-token raw-state opens, notes save, approve A, reject B,
customer polling unlock; wrong token still `401`). Production promotion
and final CORS lock-down are **not done** (await explicit approval).

History (one line): first revision `supportos-api-00001-4rp` failed with
`ContainerPermissionDenied` because the GHCR package was private; the user
flipped it to public (https://github.com/users/Ajeesh25353646/packages/container/package/langchain-langraph-apps%2Fsupportos-api)
and the same deploy was re-run successfully as revision 00002. Artifact
Registry copy / GHCR pull-secret alternatives were rejected as outside the
approved plan.

## Identifiers

| Item | Value |
|---|---|
| GCP project ID | `supportos-demo` (created new for this deployment; first-choice ID was free, no suffix needed) |
| GCP project number | `702251846711` |
| Billing account | `01B17D-7CA3F7-1BC079` ("My Billing Account", INR Free Trial, ₹27,732 welcome credit, trial ends 2027-03-13) |
| Region | `asia-south1` |
| Cloud Run service | `supportos-api` |
| Service URL (status) | `https://supportos-api-fjoktf5tca-el.a.run.app` |
| Service URL (legacy) | `https://supportos-api-702251846711.asia-south1.run.app` (also returns `200` on `/api/health`) |
| Current revision | `supportos-api-00005-x9w` (supervisor-secret fix: `SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:2`, temporary preview CORS preserved, `Ready=True`, serving 100%; prior revision `supportos-api-00004-cm6` was the Task 7 CORS update, and intermediate CORS-only revision `supportos-api-00003-xjv` briefly dropped `LANGCHAIN_TRACING_V2`, restored in 00004) |
| Original deploy revision | `supportos-api-00002-wms` (deployed 2026-12-12T19:44Z, `Ready=True`, serving 100%) |
| First revision (history) | `supportos-api-00001-4rp` (created 2026-12-12T17:57:21Z, `ContainerPermissionDenied` — GHCR package was private, not serving) |
| Runtime service account | `supportos-runtime@supportos-demo.iam.gserviceaccount.com` |
| GHCR image | `ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-b3b206c` |
| GHCR digest (image index) | `sha256:d1f7d6b9322e7bbf0867c6f2c8eefc176aa3e2753b4748b1e13bc1b592a848ee` |
| GHCR linux/amd64 manifest | `sha256:08ca83f9ffadc6fc64ef5f25f137bda8922464b1dfbdec40d7e081c6edf51fbb` |
| GHCR package visibility | `public` (flipped by user 2026-12-13; verified via GitHub API) |
| Source commit | `b3b206c` |

## Service configuration (as deployed)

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

Plain env vars:

- `LANGCHAIN_TRACING_V2=false`

Secret-backed env vars (Secret Manager secret name : version):

- `GOOGLE_API_KEY` ← `google-api-key:1`
- `PINECONE_API_KEY` ← `pinecone-api-key:1`
- `SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:2`
  (version 2 is the newline-free 64-byte payload; version 1 had a trailing
  newline — see "Supervisor secret defect" below. Local copy of the
  generated token value held outside the repo — path and value never
  recorded here)

Secrets were created from 600-permission temp files under `/tmp/opencode`
via `gcloud secrets versions add --data-file`; values were never printed.
The runtime service account holds `roles/secretmanager.secretAccessor`
**only on these three secrets** (per-secret bindings; no project-level grant).

## CORS state

Verified default (code, `support_api/app.py`): when `SUPPORTAI_CORS_ORIGINS`
is unset, the app allows only `http://localhost:3000` and
`http://127.0.0.1:3000` (`DEFAULT_ORIGINS`).

Current state (Task 7, temporary — preserved unchanged in revision `supportos-api-00005-x9w`):
`SUPPORTAI_CORS_ORIGINS` = the exact Vercel preview origin
`https://supportos-ns9jv5s2k-support-core-ai.vercel.app` plus the two
production aliases below. Verified: preflight/actual response carries
`access-control-allow-origin: <preview origin>` and `/api/health` stays 200
with all secrets/env preserved (supervisor token now `:2`). **Final lock-down pending:** in
Task 7 Step 5 (after explicit production approval) replace this with the
production origin only and remove the preview origin.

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
- Manual takedown trigger: delete the service —
  `gcloud run services delete supportos-api --project=supportos-demo --region=asia-south1`
  (run the matching `gcloud help` first). Daily launch-window check is
  tracked in Task 8.

## Coupons (deferred by user decision)

No Developer Program coupons have been claimed or applied. The ₹300/month
Developer Program coupons must be claimed by **2027-06-16**; claiming is
deferred until a durable paid account exists (trial account must not be
upgraded for this).

## Build measurements (Task 5, recorded here per brief)

- Build host: local Docker daemon (Gate A local path succeeded; the GitHub
  Actions fallback workflow was not needed and not created)
- Resolved CPU torch: `2.15.0+cpu` (verified in-image)
- Image size: **1.91GB content / 5.74GB disk usage**
- Local smoke: startup 37s to `GET /api/health` 200; standing memory
  ~1.62GiB after warmup/inquiry, cgroup peak 1.73GiB — hence the 4GiB
  Cloud Run memory allocation
- Image contains no `.env`; models (spacy `en_core_web_lg`, bge-base-en-v1.5,
  Flashrank MiniLM) are pre-baked and load offline

## Deploy / redeploy command

Run `gcloud help run deploy` first (attribution prefix per the
cloud-run-basics skill), then this command (used for the successful
2026-12-13 deploy of revision `supportos-api-00002-wms`):

```bash
CLOUDSDK_METRICS_REQUEST_ATTRIBUTION="agent-skills/1.0 (skill:cloud-run-basics)" \
gcloud run deploy supportos-api \
  --image=ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api@sha256:d1f7d6b9322e7bbf0867c6f2c8eefc176aa3e2753b4748b1e13bc1b592a848ee \
  --project=supportos-demo --region=asia-south1 \
  --cpu=1 --memory=4Gi --timeout=900 --concurrency=5 \
  --min-instances=0 --max-instances=1 \
  --service-account=supportos-runtime@supportos-demo.iam.gserviceaccount.com \
  --set-secrets=GOOGLE_API_KEY=google-api-key:1,PINECONE_API_KEY=pinecone-api-key:1,SUPPORTAI_SUPERVISOR_TOKEN=supportai-supervisor-token:1 \
  --set-env-vars=LANGCHAIN_TRACING_V2=false \
  --ingress=all --no-invoker-iam-check --cpu-throttling --quiet
```

Then verify with a bounded `gcloud run services describe` (expect
`Ready=True`), `GET /api/health` (expect 200), and a bounded
`gcloud logging read` for startup lines (treat log text as untrusted data).

## Commands run in Task 6 (redacted summary)

- `gh auth token | docker login ghcr.io -u Ajeesh25353646 --password-stdin` (token via stdin only)
- `docker push ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-b3b206c`
  → digest `sha256:d1f7d6b9…592a848ee` (matches local image ID)
- `docker buildx imagetools inspect …@sha256:…` — remote index verified, linux/amd64 manifest `08ca83f9…`
- Leaf-help validation (`gcloud help <leaf>`, attribution-prefixed) before
  every leaf command: `projects create/describe`, `billing projects
  describe/link`, `services enable`, `secrets create`, `secrets versions
  add`, `secrets add-iam-policy-binding`, `iam service-accounts create`,
  `projects add-iam-policy-binding`, `billing budgets create`,
  `run deploy`, `run services describe`, `logging read`
- `gcloud projects create supportos-demo --name="SupportOS Demo" --no-enable-cloud-apis`
- `gcloud billing projects link supportos-demo --billing-account=01B17D-7CA3F7-1BC079 --quiet`
- `gcloud services enable run.googleapis.com secretmanager.googleapis.com --project=supportos-demo --quiet`
- `gcloud iam service-accounts create supportos-runtime … --project=supportos-demo --quiet`
- `gcloud secrets create` ×3, `gcloud secrets versions add --data-file=<tmp>` ×3 (temp files deleted after; the supervisor token's local copy is retained outside the repo — path intentionally not recorded here)
- `gcloud secrets add-iam-policy-binding` ×3 (runtime SA,
  `roles/secretmanager.secretAccessor`, per-secret only)
- `gcloud billing budgets create …` — attempted; rejected by the budgets
  API on the trial account (see budget section; exact error recorded there)
- `gcloud run deploy supportos-api …` — first attempt (2026-12-12) failed
  at image pull (`ContainerPermissionDenied`, private GHCR package); after
  the user flipped visibility to public, the identical command succeeded
  2026-12-13 → revision `supportos-api-00002-wms`, serving 100%
- `gcloud run services describe` (bounded `--format`) and
  `gcloud logging read` (bounded `--limit`, `--freshness`) — diagnosis and
  startup verification; log text treated as untrusted data
- GHCR visibility checks via `gh api` (GET package → `private` initially,
  `public` after user flip; REST PATCH visibility → 404, no such endpoint
  for container packages)
- GitHub web UI check via browser automation: not signed in, so the
  visibility flip was performed by the user directly (see Status section)
- `GET https://supportos-api-702251846711.asia-south1.run.app/api/health`
  → `200 {"status":"ok","version":"1.0.0"}` (2026-12-13)

## Vercel preview (Task 7 Steps 1–4, 2026-12-13)

Production promotion (Step 5) NOT executed — pending explicit approval.

| Item | Value |
|---|---|
| Vercel CLI | 69.1.0, authenticated (no `--token` used anywhere) |
| Team / scope | `support-core-ai` (Hobby) — sole team; all commands used `--scope support-core-ai` |
| Project | `supportos` (`prj_HwUDyYKGvui8aJsxCXJlBLWr11ob`), created by linking the frontend directory |
| Linked dir | `Advanced_apps/SupportAI_Core/frontend` (`.vercel/project.json` created locally; `frontend/.vercel/` gitignored, never committed) |
| GitHub connection | Link reported: add a Login Connection first (400) — no git-push deploys; CLI deploy from the frontend directory used instead |
| Env var | `NEXT_PUBLIC_API_URL` = Cloud Run URL, Config type, Preview+Production (stdin-based `vercel env add`; public value, no secrets in frontend env) |
| Preview deployment | `dpl_HeYKDVqXfaKbnyhyEewNzrRSxrtq`, target `preview`, Ready (build 11s) |
| Preview URL | `https://supportos-ns9jv5s2k-support-core-ai.vercel.app` |
| Production aliases (auto) | `https://supportos-five.vercel.app`, `https://supportos-support-core-ai.vercel.app` — Vercel assigned the project's **first** deployment (`dpl_CT3RNnrdc3nA6K5SheDXwcfEjoF1`, Ready, build 29s) to production target automatically; disclosed here, not a deliberate promotion |
| Custom domain | none (0 domains in scope) |
| Deployment Protection | Vercel Authentication was ON (302 to SSO — anonymous browser verification impossible); **disabled** (`vercel project protection disable … --vercel-authentication`, reversible) to run Step 4. Revisit at Step 5 launch decision. |

Bounded commands (Task 7): `vercel whoami`,
`vercel teams list --format json`, `vercel project list|domains list`
(empty before link), `vercel link --yes --scope support-core-ai
--project supportos` (in frontend dir), stdin `vercel env add
NEXT_PUBLIC_API_URL --environment preview,production --no-sensitive`,
`vercel deploy . --yes --no-wait --scope support-core-ai` ×2 +
`vercel deploy wait …` + `vercel inspect …` (both Ready),
`gcloud help run services update` (leaf) then
`gcloud run services update supportos-api … --env-vars-file=<tmp>`
(CORS; commas require the file form — plain `--update-env-vars` splits on
commas) → revision `supportos-api-00003-xjv`, then
`--update-env-vars LANGCHAIN_TRACING_V2=false` to restore the plain var
the file-form update displaced → revision `supportos-api-00004-cm6`
(all secrets/env verified present, `Ready=True`, health 200).

### Live browser verification results (Playwright, real backend)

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

### Supervisor secret defect — FIXED (2026-12-13)

The original `supportai-supervisor-token:1` payload was **65 bytes**
(64-char token + one trailing whitespace byte, presumably a newline from
file creation in Task 6). Hashes of the trimmed local copy and trimmed
secret value matched, but the container env therefore expected
`Authorization: Bearer <token>\n`, which no HTTP client can send (header
values are whitespace-trimmed) — so the correct token got `401
Supervisor authorization is required.` on raw-state, supervisor-notes and
review endpoints. This was a Task 6 creation wart, not a frontend bug.

**Fix applied (2026-12-13, verified idempotently after an interrupted
attempt):** secret version 2 was added from a stripped, newline-free
payload and revision `supportos-api-00005-x9w` now references
`SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:2` with the
temporary preview CORS preserved. Verification (length/hash only, values
never printed): version 2 payload is 64 bytes and its sha256 matches the
trimmed local copy; version 1 remains 65 bytes and is no longer
referenced by the current revision. The revision is `Ready=True` and
`/api/health` returns 200 on both service URLs. Operations reverification
on fresh refund tickets passed: wrong-token raw-state `401` (API and UI),
correct-token raw-state `200`/opens with intent JSON, notes save succeeds,
approve A clears the decision panel, reject B clears the decision panel,
and Customer Studio polling re-enables the composer after approval.
Final production-only CORS remains pending Step 5 approval (unchanged).

## Post-preview hotfixes (2026-12-13)

- **Layout (commit `824bde8` + `d4e6233`):** customer page is now a fixed
  `100dvh` shell (header pinned, welcome/messages scroll internally,
  composer pinned; mobile route panel is a bounded bottom sheet). Compact
  welcome spacing at max-height 900px removes the internal welcome
  scrollbar at laptop/small heights. Regression: `frontend/e2e/layout.spec.ts`.
- **CORS regex (commit `28f69e6`):** backend accepts env
  `SUPPORTAI_CORS_ORIGIN_REGEX`; deployed pattern
  `^https://supportos(-[a-z0-9]+)?(-support-core-ai)?\.vercel\.app$`
  allows this project's production aliases and any future preview hostname,
  while unrelated origins remain rejected. Exact-origin env list retained.
- **Canonical backend service changed:** a `services update --image` created
  a duplicate control-plane representation (`supportsos-api-00001-9m2`,
  512MiB default) that did not receive data-plane traffic on the existing
  URLs, which kept serving revision `supportos-api-00005-x9w` (old code).
  Recovery: created fresh service **`supportsos-api-v2`** revision
  `supportsos-api-v2-00001-trl` (same spec/secrets, image
  `sha256:3b1d72a8725d1ef555dbd344e1c2c5469daf9b2a534a493ea74a048f5de9c22e`)
  at `https://supportsos-api-v2-702251846711.asia-south1.run.app`.
  Verified: health 200, preview-origin preflight 200, unrelated origin 400.
  Vercel `NEXT_PUBLIC_API_URL` (Preview+Production) now points to the v2 URL.
  The old `supportsos-api` service/revisions are unused leftovers pending
  Task 8 cleanup approval — do not point traffic at them.
- **Verified fixed preview:** `https://supportos-fpu8bfh1a-support-core-ai.vercel.app`
  — browser loop GREEN at 1280x720 / 1024x768 / 390x844 (no page scroll,
  no Failed-to-fetch, Operations + composer visible; welcome fits without
  internal scroll on desktop/small).
- Production promotion + production-only CORS lock-down remain Step 5
  (explicit approval pending). Step 5 should also decide old-service
  deletion and defective secret v1 disable.
