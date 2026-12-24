# Sulaiman DawaKhana - Complete Project Documentation

This document describes the repository as it exists in the current source-controlled workspace. It combines setup, architecture, source inventory, API behavior, database behavior, model behavior, frontend behavior, testing, deployment, security, and operational limitations.

## 1. Project summary

Sulaiman DawaKhana is a full-stack COVID-19 information and decision-support application. It consists of:

- A FastAPI backend that serves predictions, chat, document extraction, and symptom screening.
- A Next.js frontend that provides the chat workspace, image/report upload controls, and result display.
- Three local machine-learning/XGBoost artifacts: a chest-X-ray model, a structured blood-count model, and a symptom-screening model.
- MongoDB persistence for conversations, messages, predictions, uploaded-file metadata, and collected blood-count values.
- Groq for chat and optional image OCR, with backward-compatible Gemini environment names and ADK code retained for compatibility.

The system is not a clinically validated diagnostic product. Model labels and assessments are decision support only.

## 2. Repository layout

```text
Sulaiman_DawaKhana/
├── .gitignore
├── .vscode/settings.json
├── Agent.md
├── API-Contract.md
├── DB-Structure.md
├── README.md
├── Signals.md
├── laws.md
├── render.yaml
├── requirements.txt
├── roles.md
├── structure.md
├── task.md
├── trained_model.md
├── backend/
│   ├── chat.py
│   ├── covid_symptom_screening.py
│   ├── documents.py
│   ├── errors.py
│   ├── health.py
│   ├── predict.py
│   ├── config/
│   ├── controllers/
│   ├── database/
│   ├── gemini/
│   ├── groq/
│   ├── models/
│   ├── preprocessing/
│   ├── schemas/
│   ├── services/
│   ├── main.py
│   ├── test_*.py
│   └── README.md
├── frontend/
│   ├── app/
│   ├── components/
│   ├── fixtures/
│   ├── hooks/
│   ├── services/
│   ├── types/
│   ├── package.json
│   ├── package-lock.json
│   └── README.md
└── trained_models/
    ├── covid_image_model/covid(images).pt
    ├── covid_symptom_model/covid_symptoms.json
    ├── covid_symptom_model/metadata.json
    └── covid_text_model/covid(text).joblib
```

Generated/local directories are excluded by `.gitignore`: `.env`, `.env.*`, `.venv/`, `.venv-adk/`, `venv/`, `frontend/node_modules/`, `frontend/.next/`, `frontend/out/`, `frontend/coverage/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, `*.egg-info/`, and `*.tsbuildinfo`.

## 3. Runtime and tool versions

### 3.1 Observed environment

The environment used to inspect this workspace reported:

| Tool/runtime | Observed version |
|---|---:|
| Operating system | Windows |
| Python | 3.12.10 |
| Node.js | 22.21.1 |
| npm | 10.9.4 |
| Git | 2.53.0.windows.3 |

The Render Blueprint explicitly requests Python `3.12.8`. This is the deployment target and differs slightly from the local 3.12.10 interpreter.

### 3.2 Backend manifest

`requirements.txt` declares:

| Package | Declared constraint |
|---|---|
| FastAPI | `>=0.115,<1.0` |
| PyMongo | `>=4.11,<5.0` |
| Uvicorn | `>=0.30,<1.0` |
| python-multipart | `>=0.0.9,<1.0` |
| Joblib | `>=1.4,<2.0` |
| NumPy | `>=1.26,<3.0` |
| pandas | `>=2.2,<3.0` |
| Pillow | `>=10.4,<12.0` |
| scikit-learn | `>=1.5,<2.0` |
| PyTorch | `>=2.4,<3.0` |
| torchvision | `>=0.19,<1.0` |
| pypdf | `>=5.0,<7.0` |
| pytesseract | `>=0.3,<1.0` |
| google-adk | `==1.35.2` |
| XGBoost | `==3.4.1` |
| httpx | `>=0.27,<1.0` |
| python-dotenv | `>=1.0,<2.0` |

Versions observed in the active local Python environment were:

| Package | Observed version |
|---|---:|
| FastAPI | 0.165.0 |
| Uvicorn | 0.54.0 |
| PyMongo | 4.20.2 |
| Joblib | 1.4.2 |
| NumPy | 1.26.4 |
| pandas | 2.2.2 |
| Pillow | 10.4.0 |
| scikit-learn | 1.5.1 |
| PyTorch | 2.6.0 |
| torchvision | 0.21.0 |
| pypdf | 7.2.0 |
| pytesseract | 0.3.13 |
| google-adk | 2.14.1 |
| httpx | 0.28.1 |
| python-dotenv | 1.2.4 |

`requirements.txt` pins Google ADK to 1.35.2 and XGBoost to 3.4.1, but the inspected environment did not match the ADK pin and pip did not report XGBoost as installed. A clean environment should be rebuilt from the manifest before relying on production behavior.

### 3.3 Frontend manifest

The frontend is a private npm package named `covid-ai-chatbot-frontend`, version `0.1.0`. It requires Node.js `>=20.9.0`.

| Package | package.json constraint | Installed lock-time version |
|---|---|---:|
| Next.js | `^16.1.0` | 16.5.1 |
| React | `^19.2.0` | 19.3.1 |
| React DOM | `^19.2.0` | 19.3.1 |
| TypeScript | `^5.7.0` | 5.9.3 |
| ESLint | `^10.16.0` | 10.16.0 |
| eslint-config-next | `^16.1.0` | 16.5.1 |
| Vitest | `^5.1.2` | 5.1.2 |
| jsdom | `^29.1.1` | 29.1.1 |
| Testing Library DOM | `^10.4.2` | 10.4.2 |
| Testing Library React | `^16.3.3` | 16.3.3 |
| Testing Library user-event | `^14.6.15` | 14.6.15 |
| @types/node | `^22.0.0` | 22.20.8 |
| @types/react | `^19.0.0` | 19.3.3 |
| @types/react-dom | `^19.0.0` | 19.3.0 |

The npm lock format is lockfile version 3.

### 3.4 External services and executables

- MongoDB: optional for model-only endpoints, required for chat, conversation history, symptom screening, report persistence, and collected values.
- Groq Chat Completions API: used for chat and OCR fallback.
- Google ADK/Gemini-compatible code: retained as a compatibility path, but runtime chat defaults to Groq when `AgentService._run_agent` uses its standard runner.
- Tesseract OCR: optional local executable for report and scanned-PDF image OCR.
- Render: hosts the FastAPI backend.
- Vercel: hosts the Next.js frontend.

No exact Tesseract, MongoDB server, or hosted provider versions are declared in this repository.

## 4. Architecture

### 4.1 Request flow

The main backend flow is:

```text
Frontend/API client
  -> FastAPI route
  -> controller/service (where used)
  -> preprocessing/model or provider
  -> MongoDB repository
  -> shared API envelope
```

The application uses thin controller classes for coordinated request handling and root-level FastAPI route modules for HTTP endpoints. The route modules remain part of the monolithic `backend` package.

### 4.2 Backend application lifecycle

`backend/main.py` creates the FastAPI app, configures CORS, registers exception handlers, includes five router groups, and manages the MongoDB client in its lifespan.

Startup behavior:

1. Load settings.
2. Put settings on `app.state`.
3. Set `app.state.mongodb_client` to `None`.
4. If `MONGODB_URI` exists, create `AsyncMongoClient` with the configured server-selection timeout.
5. Initialize database collections and indexes.
6. Ignore MongoDB initialization failures with an exception log and continue startup.
7. Close the MongoDB client during shutdown.

The API title is `Doctor AI API`.

### 4.3 CORS

Default origins:

- `http://localhost:3000`
- `http://127.0.0.1:3000`

`CORS_ORIGINS` overrides the defaults as a comma-separated list. Wildcards are rejected. Origins must be absolute HTTP/HTTPS origins without paths, query strings, or fragments.

### 4.4 Shared HTTP envelope

Successful endpoints return:

```json
{
  "data": {}
}
```

Errors return:

```json
{
  "error": {
    "code": "ERROR_CODE",
    "message": "Public-safe message",
    "details": [],
    "request_id": "req_<uuid>"
  }
}
```

Unhandled exceptions are logged and returned with HTTP 500 and `INTERNAL_ERROR` without exposing stack traces.

### 4.5 Frontend architecture

The frontend uses:

- Next.js App Router
- React client components
- `services/index.ts` to select real or mock API mode
- `api-client.ts` for HTTP requests
- `mock-api-client.ts` for in-memory demo mode
- Environment validation during Vercel builds
- Security headers on every path

The UI optimistically adds sent messages, reloads conversations after results/reports, and exposes the symptom-screen state.

## 5. Backend configuration

### 5.1 Backend environment variables

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `covid-ai-chatbot-api` | FastAPI/ADK application name |
| `MONGODB_URI` | unset | MongoDB connection URI |
| `MONGODB_DATABASE` | `covid_ai_chatbot` | MongoDB database name |
| `MONGODB_SERVER_SELECTION_TIMEOUT_MS` | `5000` | MongoDB server-selection timeout |
| `GROQ_API_KEY` | unset | Groq API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model |
| `GROQ_TIMEOUT_MS` | `20000` | Groq/chat/OCR timeout |
| `CORS_ORIGINS` | local ports 3000 | Browser origins |
| `MAX_IMAGE_SIZE_BYTES` | `10485760` | 10 MiB image limit |
| `MAX_DOCUMENT_SIZE_BYTES` | `15728640` | 15 MiB report limit |

Backward-compatible variables are also recognized:

| Legacy variable | Mapped use |
|---|---|
| `GEMINI_API_KEY` | Provider key fallback |
| `GOOGLE_API_KEY` | Provider key fallback |
| `GEMINI_MODEL` | Groq-model fallback |
| `GEMINI_TIMEOUT_MS` | Groq-timeout fallback |

Precedence is process environment first, then `backend/.env`, with process values preserved. `backend/.env` is loaded relative to `backend/config/settings.py`, not relative to the shell working directory.

### 5.2 Frontend environment variables

| Variable | Default | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | `http://127.0.0.1:8000` | Browser-visible backend origin |
| `NEXT_PUBLIC_API_TIMEOUT_MS` | `60000` | Request timeout in milliseconds |
| `NEXT_PUBLIC_USE_MOCK_API` | `false` | Select in-memory fixture API |

These variables are compiled into browser code. Secrets must never be placed in them.

## 6. API endpoints

### 6.1 Health

`GET /`

- Returns `503 MONGODB_NOT_CONFIGURED` if MongoDB is not configured.
- Pings MongoDB and returns `{"ok": true, "message": "Connection established"}` when reachable.

`GET /ping-db`

- Alias behavior to the same MongoDB ping.
- Returns `503` if MongoDB is absent or unreachable.

`GET /api/v1/health`

```json
{
  "data": {
    "status": "ok",
    "service": "covid-ai-chatbot-api"
  }
}
```

### 6.2 Text prediction

`POST /api/v1/predict/text`

Accepts either:

- `text`: a JSON object containing all 22 fields; or
- Top-level structured fields in the JSON body.

Maximum `text` length is 4000 characters. Non-finite values are rejected. `sex` accepts:

- `"male"`, `"m"`, `"1"`, `"true"` -> 1
- `"female"`, `"f"`, `"0"`, `"false"` -> 0
- numeric 0 or 1

The 22 exact fields are:

`sex`, `age`, `leukocytes`, `neutrophilsP`, `lymphocytesP`, `monocytesP`, `eosinophilsP`, `basophilsP`, `neutrophils`, `lymphocytes`, `monocytes`, `eosinophils`, `basophils`, `redbloodcells`, `mcv`, `mch`, `mchc`, `rdwP`, `hemoglobin`, `hematocritP`, `platelets`, `mpv`.

Every field is required for inference. Numeric ranges are enforced by Pydantic.

Response fields:

- `prediction_id`
- `conversation_id`
- `model_type`: `text`
- `prediction`
- `confidence`
- `guidance`
- `assessment`
- `created_at`

### 6.3 Image prediction

`POST /api/v1/predict/image`

Multipart fields:

- `file`: required JPEG, PNG, or WebP image
- `conversation_id`: optional existing conversation

Limits:

- 10 MiB default maximum
- image format and decoded image validity are checked
- images are converted to RGB
- resize/normalization happen using EfficientNet-B0 conventions

Upload metadata is stored in `uploaded_covid_xrays`; the image itself is not stored.

### 6.4 Chat

`POST /api/v1/chat/message`

Request:

```json
{
  "message": "Can you explain this?",
  "conversation_id": "optional",
  "prediction_id": "optional"
}
```

Rules:

- Message length is 1–4000 characters.
- Missing `conversation_id` creates a conversation.
- `prediction_id` must belong to the supplied conversation.
- Normal messages run `AgentService`.
- If the latest prediction is in the `questions` assessment level, `ChatService` handles fixed yes/no/unsure follow-up answers.
- Provider outages and malformed responses map to safe 502/503/504 errors.

Chat can collect and confirm all 22 text-model fields before running a prediction. The confirmation workflow requires:

1. All values are present.
2. The agent presents a summary.
3. The user replies with CONFIRM in a later turn.
4. No value changes in that confirmation turn.
5. The agent calls `predict_text` at most once per request.

After prediction, collected values are reset to awaiting confirmation if all values remain complete.

`GET /api/v1/chat/history?conversation_id=<id>`

- Requires a conversation ID.
- Returns normalized messages.
- Unknown conversations return 404.

`GET /api/v1/chat/{conversation_id}`

Returns conversation metadata, chronological messages, predictions newest-first from storage normalized by the route, and public symptom-screen state.

`DELETE /api/v1/chat/{conversation_id}`

Deletes the conversation plus messages, predictions, X-ray metadata, and test-report metadata. It does not store/delete uploaded file bodies because file bodies are not persisted.

### 6.5 COVID symptom screen

`POST /api/v1/covid-symptom-screening/start`

Starts or resumes the nine-question screen.

`POST /api/v1/covid-symptom-screening/{conversation_id}/answer`

Allowed answers:

- `yes`
- `no`
- `male`
- `female`
- `stop`

The nine questions cover:

1. Cough
2. Fever
3. Sore throat
4. Shortness of breath
5. Headache
6. Age 60 or above
7. Binary gender category
8. Recent abroad travel in relation to seeking a test
9. Close contact with a COVID-positive patient

If shortness of breath is answered yes, the next response includes a warning to seek urgent care for severe or worsening symptoms.

Screen statuses:

- `in_progress`
- `completed`
- `cancelled`

Scores in `[0.10, 0.25)` are reported as inconclusive. Positive threshold is the higher of metadata threshold `0.15` and `0.25`.

### 6.6 Document extraction

`POST /api/v1/documents/extract`

Multipart fields:

- `file`: PDF only
- `conversation_id`: optional

PDF behavior:

- Uses `pypdf` embedded text extraction first.
- Falls back to Groq vision OCR for scanned or textless PDFs.

Image behavior:

- Images, including ones renamed to `.pdf`, return 415 `UNSUPPORTED_MEDIA_TYPE`.

The response includes extracted text and source metadata. Metadata includes filename, content type, size, page count, and `pdf_text` or `ocr`.

Extraction:

- Does not run a prediction model.
- Does not create a prediction record.
- Does save report metadata/text and an assistant guidance message when MongoDB is configured.
- Must be reviewed by the user because OCR/text extraction can contain mistakes.

### 6.7 Error statuses

| Status | Typical code |
|---:|---|
| 404 | `NOT_FOUND` |
| 409 | `SCREENING_NOT_ACTIVE` |
| 413 | `FILE_TOO_LARGE` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` |
| 422 | `SCHEMA_VALIDATION_ERROR`, `DOCUMENT_UNREADABLE`, `INVALID_SCREENING_ANSWER` |
| 429 | `RATE_LIMITED` |
| 502 | Provider or AI client error |
| 503 | Configuration unavailable, MongoDB unavailable, or AI service unavailable |
| 504 | Provider timeout |
| 500 | `INTERNAL_ERROR` |

## 7. MongoDB data model

The default database name is `covid_ai_chatbot`.

### 7.1 Collection initialization

`backend/database/setup.py` can be run with:

```powershell
py -3.13 -m backend.database.setup
```

Initialization is designed to be repeatable:

- Renames legacy `uploaded_files` to `uploaded_covid_xrays` while preserving records and indexes.
- Creates missing collections with JSON-schema validators.
- Updates existing collection validators using strict validation and error actions.
- Creates unique and query indexes.

The setup module uses the default database name instead of reading `MONGODB_DATABASE` for its direct CLI path.

### 7.2 `conversations`

Required fields:

- `conversation_id`: non-empty string
- `created_at`: UTC BSON date
- `updated_at`: UTC BSON date

Optional fields:

- `title`
- `session_ref`
- `collected_values`
- `covid_symptom_screening`

Indexes:

- Unique `conversation_id`
- `updated_at` descending

Collected values:

- All 22 text-model field names
- `confirmation_status`: collecting, awaiting confirmation, or confirmed

Symptom screen state:

- `status`: `in_progress`, `completed`, or `cancelled`
- `step`: 0 through 9
- `answers`: binary object for the nine fields

### 7.3 `messages`

Required fields:

- `message_id`
- `conversation_id`
- `role`: `user` or `assistant`
- `content`
- `message_type`: `text`, `prediction`, or `guidance`
- `created_at`

Optional:

- `prediction_id`

Indexes:

- Unique `message_id`
- Compound `conversation_id` ascending, `created_at` ascending

Messages are loaded oldest to newest.

### 7.4 `predictions`

Required fields:

- `prediction_id`
- `input_type`: `image`, `text`, or `symptom`
- `model_name`
- `prediction`
- `created_at`

Optional fields:

- `conversation_id`
- `message_id`
- `model_version`
- `input_reference`
- `confidence`
- `guidance`
- `follow_up`

Confidence is a numeric 0–1 value or null. The collection is not a source of the fixed assessment logic; assessments are recomputed from stored values.

Indexes:

- Unique `prediction_id`
- Compound `conversation_id` ascending, `created_at` descending

### 7.5 `uploaded_covid_xrays`

Stores file metadata only. It uses:

- `file_id`
- `filename`
- `content_type`
- `file_size`
- `storage_type`: `temporary` or `gridfs`
- `storage_reference`
- `conversation_id`
- `created_at`

Indexes:

- Unique `file_id`
- `conversation_id`

### 7.6 `uploaded_test_reports`

Stores report metadata and extracted text only:

- All upload metadata fields
- `extracted_text`

Indexes:

- Unique `file_id`
- `conversation_id`

## 8. Model catalogue

### 8.1 Chest-X-ray model

Artefact:

- `trained_models/covid_image_model/covid(images).pt`
- Size: approximately 16.34 MB

Method:

- EfficientNet-B0
- Rebuilt architecture with the dropout/number-of-classes found in checkpoint config
- CPU inference
- ImageNet normalization

Classes:

- `Covid`
- `Normal`
- `Viral_Pneumonia`

Preprocessing:

- Verify and decode image
- Require JPEG, PNG, or WebP
- Convert to RGB
- Resize to configured or default 224 pixels
- Convert to tensor
- Apply normalization mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.224]`

The catalogue reports validation macro-F1 `0.980` at epoch 13 and no test-set metrics.

### 8.2 Blood-count text model

Artefact:

- `trained_models/covid_text_model/covid(text).joblib`
- Size: approximately 6.87 MB
- Bundle structure: `model` plus `features`

Task:

- Predict an RT-PCR positive/negative result from 22 age, sex, and blood-count features.

Method:

- Extra Trees classifier with median imputation.

Documented held-out metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.816 |
| Precision | 0.789 |
| Recall | 0.600 |
| F1 | 0.682 |
| ROC-AUC | 0.898 |

The held-out recall means the previous documented evaluation missed about 40% of positive cases. It must not be used to rule out COVID-19.

### 8.3 Symptom-screen XGBoost model

Artefact:

- `trained_models/covid_symptom_model/covid_symptoms.json`
- Size: approximately 1.49 MB
- `trained_models/covid_symptom_model/metadata.json`

Feature order:

1. `cough`
2. `fever`
3. `sore_throat`
4. `shortness_of_breath`
5. `head_ache`
6. `age_60_and_above`
7. `gender`
8. `abroad`
9. `contact_with_covid_positive_patient`

All features are binary. Gender is represented as male=1/female=0.

The metadata threshold is `0.15`. The implementation additionally abstains for scores from 0.10 up to, but not including, 0.25 and uses a positive threshold of at least 0.25.

The source evaluation reports:

- Sensitivity: 62.77%
- Precision: 41.99%

These metrics have not been independently reproduced in this repository.

## 9. Assessment and follow-up rules

The fixed assessment module is `backend/services/assessment.py`.

| Assessment level | Condition |
|---|---|
| `covid` | COVID/Positive label and confidence above 0.90 |
| `reports` | COVID/Positive label and confidence from 0.70 through 0.90 |
| `questions` | COVID/Positive label and confidence above 0.50 but below 0.70 |
| `unclear` | COVID/Positive label at or below 0.50 or without confidence |
| `other` | Non-COVID label |
| `urgent` | Follow-up answer says warning signs are present |
| `test_soon` | Follow-up score reaches 2 or more |
| `watch` | Follow-up score is below 2 |
| `symptom_screen_*` | Symptom-screen positive, negative, inconclusive, or invalid |

Follow-up questions:

1. Breathing trouble, persistent chest pain, sudden confusion, or blue/grey lips
2. Positive COVID test in the last 10 days
3. Recent loss of smell or taste
4. Recent close COVID contact
5. New fever, cough, or sore throat

Scoring:

- Positive test: 3 points
- Loss of smell/taste: 2 points
- Close contact: 1 point
- Symptoms: 1 point
- Warning signs: immediately urgent
- 2 or more points: test soon
- fewer than 2 points: watch

The assessment module and these clinical questions have not been clinically reviewed and must not be treated as medical advice.

## 10. AI provider behavior

The Groq client uses `https://api.groq.com/openai/v1/chat/completions`.

Chat payloads use temperature `0.2`. OCR and image payloads use temperature `0`.

`GroqClient` handles:

- Missing configuration
- HTTP 408/504 timeout
- HTTP 429/500/502/503 service conditions
- malformed provider responses
- connection errors

Chat instructions tell the AI:

- Never diagnose or prescribe.
- Never change or contradict recorded model predictions.
- Use uploaded report text only as information.
- Encourage clinical care.
- Refer urgent emergencies to local emergency services.
- Respond in plain, short language.

The ADK agent path supports:

- `save_collected_values`
- `confirm_values`
- `predict_text`
- `get_prediction`

Tool calls are limited to 8 per request. A text prediction tool call is limited to one per request.

## 11. Frontend routes and components

### 11.1 Routes

- `/`: landing page
- `/chat`: new chat workspace
- `/chat/<conversationId>`: load one conversation

Dynamic route IDs are URL-encoded in API calls.

### 11.2 Source components

| Area | Main files |
|---|---|
| App shell | `app/layout.tsx`, `app/globals.css` |
| Landing | `app/page.tsx` |
| Chat routes | `app/chat/layout.tsx`, `app/chat/page.tsx`, `app/chat/[id]/page.tsx` |
| Main workspace | `components/chat-workspace.tsx` |
| Image upload | `components/image-upload.tsx` |
| Report upload | `components/document-upload.tsx` |
| Composer | `components/message-composer.tsx` |
| Message rendering | `components/message-list.tsx` |
| Prediction results | `components/prediction-card.tsx`, `components/results-panel.tsx` |
| API client | `services/api-client.ts` |
| Mock API | `services/mock-api-client.ts` |
| API selection | `services/index.ts` |
| Error mapping | `services/error-message.ts` |
| API types | `types/api.ts` |

### 11.3 Mock mode

Set `NEXT_PUBLIC_USE_MOCK_API=true` to use fixtures instead of FastAPI. Mock behavior includes:

- In-memory conversations
- Seeded conversation `conv_abc123`
- Text/image/chat endpoints
- Document extraction with sample text
- Symptom screening
- 422 validation for overlong/empty text
- 413 and 415 upload validation
- 404 unknown conversations

The demo is reset on page reload.

### 11.4 Security headers

Every frontend path receives:

- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`

The `X-Powered-By` header is disabled.

The frontend also disables dev-server cross-origin access except for configured private-network origin patterns and LAN origin ranges.

## 12. Local setup

### 12.1 Backend

From the repository root:

```powershell
py -3.13 -m pip install -r requirements.txt
Copy-Item backend/.env.example backend/.env
py -3.13 -m uvicorn backend.main:app --reload
```

Set at least `MONGODB_URI` and `GROQ_API_KEY` for their corresponding features. The API can start and answer `/api/v1/health` without these credentials.

Initialize MongoDB:

```powershell
py -3.13 -m backend.database.setup
```

Backend endpoints are then available from `http://127.0.0.1:8000`.

### 12.2 Frontend

From `frontend/`:

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000` or `http://127.0.0.1:3000`.

### 12.3 Mock frontend

Set:

```text
NEXT_PUBLIC_USE_MOCK_API=true
```

No backend is required.

## 13. Build and test commands

### 13.1 Backend

Declared documentation commands:

```powershell
py -3.13 -m unittest discover -v
py -3.13 -m backend.database.setup
```

Backend test files in the repository:

- `test_agent_service.py`
- `test_api_skeleton.py`
- `test_assessment.py`
- `test_chat_service.py`
- `test_collected_values.py`
- `test_covid_symptom_screening.py`
- `test_database_setup.py`
- `test_frontend_integration.py`
- `test_main.py`
- `test_phase2_prediction.py`
- `test_settings.py`
- `test_uploaded_reports.py`

`try_agent.py` is an interactive/manual script rather than a test module.

### 13.2 Frontend scripts

| Script | Command |
|---|---|
| Development | `npm run dev` |
| Production build | `npm run build` |
| Production server | `npm start` |
| ESLint | `npm run lint` |
| ESLint fixes | `npm run lint:fix` |
| TypeScript check | `npm run typecheck` |
| Vitest | `npm test` |
| Vercel build | `npm run vercel-build` |

`vercel-build` runs lint, typecheck, Vitest with at most two workers, and Next.js build.

Frontend test files:

- `deployment-env.test.ts`
- `next.config.test.ts`
- `chat-workspace.test.tsx`
- `document-upload.test.tsx`
- `image-upload.test.tsx`
- `message-composer.test.tsx`
- `message-list.test.tsx`
- `results-panel.test.tsx`
- `api-client.test.ts`
- `error-message.test.ts`
- `mock-api-client.test.ts`

## 14. Deployment

### 14.1 Render backend

`render.yaml` declares:

- Service type: web
- Name: `sulaiman-dawakhana-api`
- Runtime: Python
- Root directory: repository root
- Plan: Standard
- Build: `pip install -r requirements.txt`
- Start: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Health check: `/api/v1/health`
- Python: `3.12.8`

Required/optional Render environment values:

- `MONGODB_URI`
- `MONGODB_DATABASE=covid_ai_chatbot`
- `MONGODB_SERVER_SELECTION_TIMEOUT_MS=5000`
- `GROQ_API_KEY`
- `GROQ_TIMEOUT_MS=20000`
- `CORS_ORIGINS`

Keep root directory `.`; both `backend/` and `trained_models/` must be present.

### 14.2 Vercel frontend

Set the frontend root directory to `frontend`.

Real API:

```text
NEXT_PUBLIC_USE_MOCK_API=false
NEXT_PUBLIC_API_BASE_URL=https://<render-host>
NEXT_PUBLIC_API_TIMEOUT_MS=60000
```

Demo:

```text
NEXT_PUBLIC_USE_MOCK_API=true
```

Vercel build:

1. Validates that real API mode has an HTTPS origin.
2. Runs ESLint.
3. Runs TypeScript.
4. Runs Vitest.
5. Runs `next build`.

An existing site served over HTTPS must not use an `http://` API origin.

## 15. Source inventory

### 15.1 Root documentation and configuration

- `README.md`: repository-level setup and deployment overview.
- `backend/README.md`: backend setup, provider configuration, OCR, screening, and deployment.
- `frontend/README.md`: frontend setup, mock mode, deployment, and routes.
- `API-Contract.md`: API envelopes and endpoint contract.
- `DB-Structure.md`: MongoDB design and retention notes.
- `structure.md`: repository structure.
- `Agent.md`, `Signals.md`, `laws.md`, `roles.md`, `task.md`: project planning/domain guidance.
- `trained_model.md`: model catalogue and clinical limitations.
- `render.yaml`: backend Render deployment.
- `requirements.txt`: backend dependencies.
- `.vscode/settings.json`: enables VS Code environment-file loading.

### 15.2 Backend source modules

API:

- `main.py`
- `chat.py`
- `covid_symptom_screening.py`
- `documents.py`
- `errors.py`
- `health.py`
- `predict.py`

Configuration:

- `config/settings.py`

Controllers:

- `controllers/chat_controller.py`
- `controllers/prediction_controller.py`

Database:

- `database/repositories.py`
- `database/schema.py`
- `database/setup.py`

Models:

- `models/covid_symptom_model.py`
- `models/image_model.py`
- `models/text_model.py`
- `models/model_router.py`
- `models/agent_tools.py`

Preprocessing:

- `preprocessing/image_preprocessing.py`
- `preprocessing/text_preprocessing.py`

Providers:

- `groq/client.py`
- `gemini/client.py`

Schemas:

- `schemas/chat.py`
- `schemas/common.py`
- `schemas/prediction.py`

Services:

- `services/agent_service.py`
- `services/assessment.py`
- `services/chat_service.py`
- `services/covid_symptom_screening_service.py`
- `services/document_extraction_service.py`
- `services/prediction_service.py`

### 15.3 Frontend source modules

Source-controlled frontend files include:

- 4 app files
- 12 component/test files
- 7 service/test files
- 2 fixture/config helper areas
- 1 API type module
- 1 global stylesheet
- 1 Vitest setup and 1 Vitest config
- 1 Next.js config and test
- 1 TypeScript config
- 1 package manifest and lock

## 16. Security and data handling

- API keys and MongoDB URIs must remain server-side.
- `.env` and `.env.*` are ignored except for example files.
- CORS rejects wildcard origins.
- Frontend `NEXT_PUBLIC_*` variables must not contain secrets.
- Uploaded image/report bodies are processed in memory.
- MongoDB stores image/report metadata and report extracted text, not file bodies.
- `uploaded_test_reports.extracted_text` is untrusted input.
- Conversation deletion removes associated database records.
- Provider response bodies are not returned verbatim.
- HTTP error responses include no stack traces or credentials.
- Joblib and PyTorch checkpoint loading must only be used with trusted artifacts.
- The repository should be scanned for exposed credentials before new deployments.

## 17. Clinical and model limitations

This repository is for educational/research decision support.

Known limitations:

- Chest-X-ray metrics are incomplete; no test-set metrics are documented.
- The blood-count model misses positive cases in the documented held-out evaluation.
- The symptom model has limited sensitivity and precision and requires independent validation.
- The binary gender feature in the symptom model is a data limitation.
- Follow-up questions and assessment wording have not been clinically reviewed.
- OCR can misread report text.
- User text, report text, and provider output must not alter or replace model output.
- No model should be used to rule out COVID-19 or provide a diagnosis.
- Severe or worsening breathing difficulty requires urgent medical care.
- Positive PCR/lab tests should override this system's uncertainty.
- Clinical sign-off and data provenance review are needed before production use.

## 18. Known documentation and implementation inconsistencies

The repository contains legacy names and compatibility aliases:

- Chat provider code refers to Gemini in some classes and files, but runtime configuration and HTTP calls use Groq with Gemini-compatible aliases.
- `GEMINI_API_KEY` and `GEMINI_MODEL` remain accepted.
- `MONGODB_DATABASE` is respected by the FastAPI lifespan, but `backend.database.setup` has a hard-coded default database name.
- `requirements.txt` declares Google ADK 1.35.2, while the inspected environment had 2.14.1.
- The active environment does not show XGBoost from pip, even though it is required for symptom screening.
- `structure.md` may be less current than the Git-tracked file inventory.
- `task.md`, `Agent.md`, and related planning documents describe historical team phases and may not reflect all current implementation details.
- The `backend/controllers/` classes are thin wrappers; routes currently use services directly.
- The legacy API contract contains some proposed/older text, while route code is the executable source of truth.
