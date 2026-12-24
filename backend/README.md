# COVID-19 AI Chatbot backend

From the project root, install the backend dependencies into the same Python
interpreter selected in VS Code. For Python 3.13:

```powershell
py -3.13 -m pip install -r requirements.txt
```

Put `MONGODB_URI=...` and `GROQ_API_KEY=...` in `backend/.env`. The backend
loads this file relative to its source location, regardless of the current
working directory. Existing process environment variables take precedence.
Do not leave template placeholders in the URI or commit `.env`; Git ignores it.
The cluster hostname shown in the supplied guide is `cluster0.174prf0.mongodb.net`.
Clear any stale `MONGODB_URI` from the current PowerShell session if you want
the value in `backend/.env` to take effect, then start the API from the project root:

```powershell
Remove-Item Env:MONGODB_URI -ErrorAction SilentlyContinue
py -3.13 -m uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/` or `http://127.0.0.1:8000/ping-db`. A successful
connection returns HTTP 200 and `{"ok": true, "message": "Connection established"}`.
Connection errors return HTTP 503.

The API contract health endpoint is available at
`http://127.0.0.1:8000/api/v1/health`.

## COVID symptom screen

The chat workspace includes a deterministic nine-question COVID symptom screen
that does not require the separate 22-value blood-count model. It uses the
XGBoost artifact in `trained_models/covid_symptom_model/` and saves the answers,
progress, and result with the conversation. Users can stop the screen at any
time. Results are explicitly labeled as a research screen, not a diagnosis;
the model can miss cases, and users should rely on a COVID test and clinician
for care decisions. Severe or worsening shortness of breath warrants urgent care.

The artifact's source evaluation reports 62.77% sensitivity and 41.99% precision.
Those metrics have not been independently reproduced from the source dataset in
this repository; they should not be treated as a guarantee of performance on
current users or populations. Values in the confidence band `[0.10, 0.25)` are
reported as inconclusive rather than as a positive/negative result.

The chat agent uses Groq tool calling: the model calls `save_collected_values`,
`confirm_values`, `predict_text` and `get_prediction` (in `models/agent_tools.py`)
to collect the 22 blood values and run the blood model after the user replies
CONFIRM. Each agent turn takes one to three Groq requests, and each chat message
also takes one short topic check. Check your Groq plan's request and token
limits: a free plan with 100 requests a day allows only a few dozen messages.

Configure Groq for chat on the backend with `GROQ_API_KEY`. The optional
`GROQ_MODEL` setting defaults to `qwen/qwen3.8-27b`. The model must support tool calling (for the agent) and images (for report OCR and the chest X-ray check); `GROQ_TIMEOUT_MS`
defaults to `20000` milliseconds and applies to chat and OCR provider requests.
`MONGODB_SERVER_SELECTION_TIMEOUT_MS` defaults to `5000`. Keep these values in
the backend environment, never in frontend configuration. Missing credentials
and provider outages return a safe service-unavailable error; provider timeouts
return HTTP 504.

## Deploy the backend to Render

The root `render.yaml` defines the Python web service, health check, start
command, and a Standard instance suitable for the in-process PyTorch models.
This plan is paid; review Render's current pricing or change the plan before
creating the service if needed. Create the service from the repository's
Blueprint. Set the prompted
`MONGODB_URI`, `GROQ_API_KEY`, and `CORS_ORIGINS` values in Render. For
`CORS_ORIGINS`, enter comma-separated origins including the Vercel production
domain, for example `https://your-app.vercel.app`; do not include URL paths or
use `*`. Add any Vercel preview origins that need browser access. Keep secrets
in Render environment variables; never commit them.

Render installs `requirements-render.txt`, which uses CPU-only PyTorch and
XGBoost wheels.
If creating a web service manually rather than using the Blueprint, use
`pip install -r requirements-render.txt` as the build command. CPU-only
dependencies reduce the deployment artifact; they do not guarantee that the
image model will fit within a 512 MB instance.

Render's health check uses `/api/v1/health`. MongoDB and Groq credentials are
needed for their respective features, but not for the health check. After the
backend is live, set Vercel's `NEXT_PUBLIC_API_BASE_URL` to the Render HTTPS
service origin and redeploy.

Initialize the MongoDB collections using the same `backend/.env` file:

```powershell
py -3.13 -m backend.database.setup
```

Run the unit tests with:

```powershell
py -3.13 -m unittest discover -v
```

## Test-report OCR and document extraction

The `POST /api/v1/documents/extract` endpoint accepts PDF
documents up to 15 MB by default. Images are rejected with an error message. PDFs with embedded text are extracted locally
with `pypdf`.

Scanned-PDF OCR first uses Tesseract when it is installed and
available in `PATH`. If Tesseract is unavailable (as on Render's Python
runtime), configure `GROQ_API_KEY` to use Groq OCR with the vision-capable
`GROQ_MODEL`. Scanned PDFs are read page by page, as images, for at most 5 pages. The OCR fallback must not
produce or alter medical predictions.

Override limits with `MAX_DOCUMENT_SIZE_BYTES`. Document extraction does not
run a COVID-19 model and should be treated only as text extraction; extracted
text requires user review and must not be presented as a diagnosis.

The MongoDB password appears in the supplied installation guide. Rotate that credential
before using it outside this local connectivity check.
