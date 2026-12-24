# Next.js frontend

The frontend uses the App Router and calls the FastAPI service through `services/api-client.ts`. It does not connect to MongoDB or load model files.

## Start locally

Start the backend first, from the project root (see `backend/README.md`):

```powershell
py -3.13 -m uvicorn backend.main:app --reload
```

Then, in a second terminal, from `frontend/`:

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

Set `NEXT_PUBLIC_API_BASE_URL` in `.env.local` to the FastAPI origin. The client follows `API-Contract.md`; requests time out after 60 seconds by default, configurable with `NEXT_PUBLIC_API_TIMEOUT_MS`. In development, the backend accepts browser requests only from `http://localhost:3000` and `http://127.0.0.1:3000`, so open the site at one of those. Restart `npm run dev` after changing `.env.local`.

`predictText` is not used by the UI yet: the text model needs 22 structured age, sex and blood-count values, which the backend accepts as JSON inside `text`. Free text is rejected with 422.

The chat page offers a separate nine-question COVID symptom screen. It does not
use the 22-value blood-count model. The screen is a research aid, not a
diagnosis, and its reported evaluation metrics have not been independently
reproduced from source data in this repository.

## Mock mode (Phase 0 fixtures)

The real backend is the default. Set `NEXT_PUBLIC_USE_MOCK_API=true` in `.env.local` to run the UI without it. Components import `api` from `services/index.ts`, which then uses `services/mock-api-client.ts`: an in-memory client seeded from `fixtures/phase0.ts` (the `API-Contract.md` examples). It supports every endpoint, resets on page reload, and mirrors the backend's validation: 422 `SCHEMA_VALIDATION_ERROR` (with field `details`) for empty or over-4,000-character messages and text, 415 for images other than JPEG, PNG or WebP, 413 for images over 10 MB, and 404 for unknown conversations. A chat message that sends a `prediction_id` gets a reply restating that result as decision support, not a diagnosis. Open `/chat/conv_abc123` for the seeded conversation. Set the flag back to `false` to use FastAPI; no component changes are needed.

Run `npm test` for the service and component tests.

## Test-report extraction

The chat UI includes a separate **Add test report** action. Only PDF
files are accepted, with a 15 MB default limit; images show an error. The frontend sends
the file to `POST /api/v1/documents/extract` and displays extracted text for
review. Document extraction is separate from image/text COVID-19 prediction;
it does not create a model prediction or diagnosis.

Mock mode returns a sample extracted report so the upload flow can be tested
without the backend. Configure `NEXT_PUBLIC_USE_MOCK_API=true` as described
above.

## Deploy to Vercel

1. Import the GitHub repository in Vercel and set **Root Directory** to `frontend`. Vercel detects Next.js; leave the build and install commands at their defaults.
2. Under **Settings → Environment Variables**, set one of these, for Production and Preview:
   - **Demo deploy (no backend yet):** `NEXT_PUBLIC_USE_MOCK_API=true`. The chat page shows a "Demo mode" notice, because replies and model results are sample data.
   - **Real backend:** `NEXT_PUBLIC_USE_MOCK_API=false` and `NEXT_PUBLIC_API_BASE_URL=https://<your Render service host>`. Optionally set `NEXT_PUBLIC_API_TIMEOUT_MS` (positive integer milliseconds; defaults to `60000`).
3. Deploy. Vercel runs the `vercel-build` script: lint, type check and tests, then `next build`. A failing check stops the deploy.

For the backend, deploy the repository's `render.yaml` Blueprint. Configure
Render's `CORS_ORIGINS` with the exact Vercel site origins (comma-separated,
including `https://` and excluding paths). CORS is not a substitute for keeping
MongoDB and Gemini credentials private: set `MONGODB_URI` and `GEMINI_API_KEY`
only in Render. The backend returns structured errors with request IDs; the
browser maps timeouts, rate limits, and service errors to user-safe messages.

The build also stops, with a message naming the setting to fix, when the real API is selected without an `https://` API URL. A site served over HTTPS cannot call an `http://` API, and without a URL the browser would try `127.0.0.1`. `NEXT_PUBLIC_*` values are built into the browser code, so change them in Vercel and **redeploy**; never put secrets in them. The Gemini key and the MongoDB URI belong to the backend only.

Every page is served with basic security headers; see `next.config.ts`.

## Routes

- `/` — landing page
- `/chat` — start a conversation
- `/chat/[id]` — load and continue a conversation

Run `npm run lint` for ESLint and `npm run typecheck` for TypeScript checks.
