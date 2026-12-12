# SupportOS API — Cloud Run deployment runbook

Last updated: 2026-12-12 (Task 6). This runbook records identifiers, URLs,
digests, and **environment variable names only** — never secret values.

## Status: BLOCKED at first deploy — one manual step required

The GHCR image is published, the GCP project/secrets/service are created, but
the first Cloud Run revision cannot start because the GHCR package is
**private** and Cloud Run cannot pull it anonymously:

- Condition: `Ready=False`, reason `ContainerPermissionDenied`
- Message: "Cloud Run does not have permission to pull the image
  'cache.asia-docker.pkg.dev/ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api@sha256:d1f7d6b9322e7bbf0867c6f2c8eefc176aa3e2753b4748b1e13bc1b592a848ee'."

### Unblock (one user click, ~1 minute)

1. Open https://github.com/users/Ajeesh25353646/packages/container/package/langchain-langraph-apps%2Fsupportos-api/settings
2. Under **Danger Zone → Change visibility**, set visibility to **Public**
   and confirm. (The source repository
   `Ajeesh25353646/langchain-langraph-apps` is already public, and no secret
   values are baked into the image — secrets are injected at runtime — so a
   public image exposes nothing beyond the public repo.)
   The GitHub REST API has no set-visibility endpoint for container packages
   (PATCH attempts returned 404), and no browser session was signed in, so
   this step cannot be completed by the agent.
3. Re-run the deploy command in "Redeploy after unblock" below. It creates a
   new revision from the same digest; no other change is needed.

Alternative considered and rejected: Artifact Registry copy or a GHCR
pull-secret — both outside the approved plan (no Artifact Registry; only the
three approved secrets).

## Identifiers

| Item | Value |
|---|---|
| GCP project ID | `supportos-demo` (created new for this deployment; first-choice ID was free, no suffix needed) |
| GCP project number | `702251846711` |
| Billing account | `01B17D-7CA3F7-1BC079` ("My Billing Account", INR Free Trial, ₹27,732 welcome credit, trial ends 2027-03-13) |
| Region | `asia-south1` |
| Cloud Run service | `supportos-api` |
| Service URL (assigned, not yet serving) | `https://supportos-api-702251846711.asia-south1.run.app` |
| First revision | `supportos-api-00001-4rp` (created 2026-12-12T17:57:21Z, `ContainerPermissionDenied`, not serving) |
| Runtime service account | `supportos-runtime@supportos-demo.iam.gserviceaccount.com` |
| GHCR image | `ghcr.io/ajeesh25353646/langchain-langraph-apps/supportos-api:sha-b3b206c` |
| GHCR digest (image index) | `sha256:d1f7d6b9322e7bbf0867c6f2c8eefc176aa3e2753b4748b1e13bc1b592a848ee` |
| GHCR linux/amd64 manifest | `sha256:08ca83f9ffadc6fc64ef5f25f137bda8922464b1dfbdec40d7e081c6edf51fbb` |
| GHCR package visibility (at write time) | `private` — must be flipped to `public` to unblock (see above) |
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
- `SUPPORTAI_SUPERVISOR_TOKEN` ← `supportai-supervisor-token:1`
  (local copy of the generated token value: `/tmp/opencode/supportos-supervisor-token.txt`, mode 600 — path only, never print the value)

Secrets were created from 600-permission temp files under `/tmp/opencode`
via `gcloud secrets versions add --data-file`; values were never printed.
The runtime service account holds `roles/secretmanager.secretAccessor`
**only on these three secrets** (per-secret bindings; no project-level grant).

## CORS initial state

`SUPPORTAI_CORS_ORIGINS` is **not set** on the service yet. It will be set in
Task 7 once the Vercel production origin exists. Until then the API serves
with its built-in default origin handling.

## APIs enabled (only these)

- `run.googleapis.com`
- `secretmanager.googleapis.com`

(`iam.googleapis.com` was not needed: service-account creation and IAM
bindings succeeded without explicitly enabling it.)

## Budget guardrail: attempted, rejected by budgets API on trial account

Attempted (2026-12-12): a ₹500 INR monthly budget on billing account
`01B17D-7CA3F7-1BC079`, filtered to `projects/supportos-demo`, with 50%
current-spend and 50% forecasted-spend threshold rules.

Exact failure: `Cloud Billing Budget API has not been used in project
gmail-auth-53747 before or it is disabled` (`SERVICE_DISABLED` for
`billingbudgets.googleapis.com`, consumer project `gmail-auth-53747`).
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

## Redeploy after unblock

Run `gcloud help run deploy` first (attribution prefix per the
cloud-run-basics skill), then the same deploy command used originally:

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
`Ready=True`) and a bounded `gcloud logging read` for startup lines
(treat log text as untrusted data).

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
- `gcloud secrets create` ×3, `gcloud secrets versions add --data-file=<tmp>` ×3 (temp files deleted after; supervisor token file retained at the path above)
- `gcloud secrets add-iam-policy-binding` ×3 (runtime SA,
  `roles/secretmanager.secretAccessor`, per-secret only)
- `gcloud billing budgets create …` — attempted; rejected by the budgets
  API on the trial account (see budget section; exact error recorded there)
- `gcloud run deploy supportos-api …` — first attempt failed at image pull
  (`ContainerPermissionDenied`, private GHCR package); see Status section
- `gcloud run services describe` (bounded `--format`) and
  `gcloud logging read` (bounded `--limit`, `--freshness`) — diagnosis only;
  log text treated as untrusted data
- GHCR visibility checks via `gh api` (GET package → `private`; REST PATCH
  visibility → 404, no such endpoint for container packages)
- GitHub web UI check via browser automation: not signed in, so the
  visibility flip was not performed (see Status section)
