# SupportOS Frontend

Next.js App Router interface for SupportAI Core. It provides the Customer Studio and Operations dashboard through the FastAPI adapter in `api_server.py`.

## Develop

Start the Python API on port 8000, then run:

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. `NEXT_PUBLIC_API_URL` defaults to `http://localhost:8000`. The API accepts the exact origins listed in `SUPPORTAI_CORS_ORIGINS` on the Python side.

Ticket state is held in memory by the existing graph and ticket registry. Use one API process; state is lost on restart.

## Verify

```bash
npm test
npm run typecheck
npm run lint
npm run build
npx playwright install chromium
npm run test:e2e
```

Unit tests use Vitest and Testing Library. Playwright uses a mocked API and covers desktop, tablet, mobile, streaming, feedback, review, failure recovery, keyboard focus, and reduced motion.
