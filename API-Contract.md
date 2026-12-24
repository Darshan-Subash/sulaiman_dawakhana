**COVID-19 AI CHATBOT**

API Contract

**Sections 4 and 5**

Shared response and error conventions, followed by the complete endpoint specifications.

# 4. Shared response and error conventions

## 4.1 Success responses

The examples below use a consistent top-level data object. This envelope is a proposed convention for joint approval; if adopted, all endpoints should follow it.

```json
{
  "data": {
    "conversation_id": "conv_abc123"
  }
}
```

## 4.2 Error response

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "The request could not be processed.",
    "details": [
      {
        "field": "text",
        "issue": "This field is required."
      }
    ],
    "request_id": "req_xyz789"
  }
}
```

| **HTTP status** | **Suggested use**                                                              | **Example error code**  |
|-----------------|--------------------------------------------------------------------------------|-------------------------|
| 400             | Malformed request or invalid input.                                            | VALIDATION_ERROR        |
| 404             | Conversation or requested resource does not exist.                             | NOT_FOUND               |
| 413             | Uploaded image exceeds the agreed size limit.                                  | FILE_TOO_LARGE          |
| 415             | Unsupported image media type.                                                  | UNSUPPORTED_MEDIA_TYPE  |
| 422             | Well-formed request fails schema validation (if FastAPI uses this convention). | SCHEMA_VALIDATION_ERROR |
| 429             | Rate limit exceeded (if enabled).                                              | RATE_LIMITED            |
| 500             | Unexpected backend error.                                                      | INTERNAL_ERROR          |
| 502 / 503       | External AI dependency unavailable or backend temporarily unavailable.         | AI_SERVICE_UNAVAILABLE  |
| 504             | External dependency or inference operation timed out.                          | UPSTREAM_TIMEOUT        |

Status-code mapping is a proposal, not a confirmed project decision. Team B should standardize FastAPI exception handling and Team A should map the agreed error codes to user-facing states. Do not expose stack traces, secrets, or provider credentials.

# 5. Endpoint specifications

## 5.1 Image prediction

**POST /api/v1/predict/image**

Purpose: accept a medical image, validate it, run the independent COVID-19 image preprocessing/model pipeline, and return the model result and associated guidance.

| **Request property** | **Type**         | **Required** | **Description**                                                                                             |
|----------------------|------------------|--------------|-------------------------------------------------------------------------------------------------------------|
| file                 | File (multipart) | Yes          | Image file. Field name “file” is proposed and must be jointly confirmed.                                    |
| conversation_id      | string           | No           | Existing conversation ID; if omitted, backend may create a conversation and return its ID (joint decision). |

Content-Type: multipart/form-data. Team B must validate media type and file size before inference. The exact accepted extensions/MIME types and maximum size are joint decisions and must be documented before implementation.

```http
POST /api/v1/predict/image
Content-Type: multipart/form-data
```

```
file=<binary image>
conversation_id=conv_abc123 (optional)
```

Illustrative success response (prediction labels and confidence values depend on the trained model; the values below are examples only):

```json
{
  "data": {
    "prediction_id": "pred_img_001",
    "conversation_id": "conv_abc123",
    "model_type": "image",
    "prediction": "MODEL_OUTPUT_LABEL",
    "confidence": 0.92,
    "guidance": "Decision-support guidance reviewed for the application.",
    "created_at": "2026-12-10T08:30:00Z"
  }
}
```

- The backend owns image preprocessing and inference; the frontend must not import model files.

- Images may be processed temporarily and discarded. Persist file metadata only where appropriate; persistent image storage / GridFS is optional and requires a separate decision.

- Confidence is optional and must be omitted or null if the model does not provide a meaningful confidence value.

- Before inference, the backend checks that the upload is a chest X-ray (a colour check, then a vision-model check when `GROQ_API_KEY` is set). Anything else returns 422 with code `NOT_A_CHEST_XRAY` and a message the frontend can show as is.

### Result assessment

Image, text, and symptom-screen predictions, here and in `GET /api/v1/chat/{id}`, also carry an `assessment`: what to tell the user, in plain language. Show this instead of the raw `prediction` label. `prediction` and `confidence` are always the model's unchanged output.

```json
"assessment": { "level": "questions", "title": "We're not sure yet", "message": "..." }
```

| **Level** | **When** |
|---|---|
| covid | COVID result, confidence above 0.90. The only level that says the result looks like COVID-19. For the image model the wording also says the model is untested on new patients. |
| reports | COVID result, 0.70 to 0.90. Asks the user to upload or type in any medical reports. |
| questions | COVID result, above 0.50 and below 0.70. Yes/no questions are asked through `POST /chat/message`. |
| test_soon, watch, urgent | Outcome of those questions. |
| unclear | COVID result, confidence 0.50 or lower, or missing. |
| other | Any other model result. |

A new prediction also adds an assistant message of type `prediction` to its conversation. The rules, questions and points are in `backend/services/assessment.py` and need clinical review before real use.

## 5.2 Text prediction

**POST /api/v1/predict/text**

Purpose: submit text to the COVID-19 text preprocessing and model inference pipeline.

| **Request property** | **Type** | **Required** | **Description**                                                                          |
|----------------------|----------|--------------|------------------------------------------------------------------------------------------|
| text                 | string   | Yes          | Text to classify using the COVID-19 text-based model.                                    |
| conversation_id      | string   | No           | Existing conversation ID; backend creation behavior must match the image/chat endpoints. |

```json
{
  "text": "Example COVID-19 related text for classification.",
  "conversation_id": "conv_abc123"
}
```

```json
{
  "data": {
    "prediction_id": "pred_txt_001",
    "conversation_id": "conv_abc123",
    "model_type": "text",
    "prediction": "MODEL_OUTPUT_LABEL",
    "confidence": 0.87,
    "guidance": "Decision-support guidance reviewed for the application.",
    "created_at": "2026-12-10T08:35:00Z"
  }
}
```

The prediction label set, minimum/maximum text length, preprocessing behavior, and confidence semantics must be documented by Team B once the trained model interface is finalized.

## 5.3 COVID symptom screen

**POST /api/v1/covid-symptom-screening/start**

Starts or resumes a nine-question symptom-and-exposure screen. The request may
include a `conversation_id`; if omitted, a new conversation is created. Answers
are submitted one at a time to
`POST /api/v1/covid-symptom-screening/{conversation_id}/answer` as one of
`yes`, `no`, `not sure`, `male`, `female`, or `stop`. For yes/no questions,
`not sure` is recorded and counted as `no` to match the binary research model.
The gender options reflect the underlying research artifact's binary feature
and are a limitation of that model.
`GET /api/v1/covid-symptom-screening/{conversation_id}` returns public progress
without returning the saved answers.

The final response includes a `symptom` prediction with an assessment. It does
not include a confidence score. Model scores in `[0.10, 0.25)` are abstained
from as inconclusive. The source evaluation reported 62.77% sensitivity and
41.99% precision; these metrics have not been independently reproduced from
source data in this repository. A negative screen cannot rule out COVID-19.
This is a research screen, not a diagnosis; use a COVID test and a healthcare
professional for care decisions.

## 5.4 Chat message and follow-up

**POST /api/v1/chat/message**

Purpose: send a user message or follow-up question to the chatbot. Team B's Chat Service may call Gemini with relevant conversation and prediction context.

| **Request property** | **Type** | **Required**                               | **Description**                                                                                    |
|----------------------|----------|--------------------------------------------|----------------------------------------------------------------------------------------------------|
| message              | string   | Yes                                        | User's message or follow-up question.                                                              |
| conversation_id      | string   | No for first message; yes for continuation | Conversation to continue. If omitted on the first message, backend creates one and returns its ID. |
| prediction_id        | string   | No                                         | Optional prediction reference when the user is asking about a specific prediction.                 |

```json
{
  "message": "Can you explain what this result means?",
  "conversation_id": "conv_abc123",
  "prediction_id": "pred_img_001"
}
```

```json
{
  "data": {
    "conversation_id": "conv_abc123",
    "message_id": "msg_assistant_002",
    "role": "assistant",
    "message": "I can explain the model output and its limitations...",
    "created_at": "2026-12-10T08:40:00Z",
    "prediction_id": null
  }
}
```

- The chat agent (`backend/services/agent_service.py`) answers messages. It reads uploaded reports and the referenced prediction, collects the 22 blood-count values, asks the user to reply CONFIRM, and only then runs the text model.

- While the referenced prediction is at assessment level `questions`, the message is an answer to a fixed follow-up question and is scored by `ChatService` instead.

- `prediction_id` in the response is the ID of a prediction the agent recorded in this reply, or `null`. When it is set, the client should reload the conversation to show the new result.

- Backend persists the user message and assistant response in MongoDB.

- Gemini may explain or discuss the available prediction and conversation context.

- Gemini must not replace, alter, or contradict the trained model's recorded prediction as if it were a new model result.

- The assistant response must not present the prediction as a confirmed diagnosis.

## 5.5 Retrieve conversation history

**GET /api/v1/chat/history**

Purpose: retrieve a list of conversations or a conversation's message history. The workflow requires a conversation_id query parameter, but the exact response behavior is a joint decision.

```http
GET /api/v1/chat/history?conversation_id=conv_abc123
```

```json
{
  "data": {
    "conversation_id": "conv_abc123",
    "messages": [
      {
        "message_id": "msg_user_001",
        "role": "user",
        "message": "Please explain this result.",
        "created_at": "2026-12-10T08:39:00Z"
      },
      {
        "message_id": "msg_assistant_002",
        "role": "assistant",
        "message": "I can explain the model output...",
        "created_at": "2026-12-10T08:40:00Z"
      }
    ]
  }
}
```

Joint decision required: define whether this endpoint always requires conversation_id or supports an unfiltered list of conversations. If pagination is needed, agree query parameters and response metadata before implementation.

## 5.6 Retrieve one conversation

**GET /api/v1/chat/{id}**

Purpose: retrieve a specific conversation, including its associated messages and (if agreed) prediction summaries.

```http
GET /api/v1/chat/conv_abc123
```

```json
{
  "data": {
    "conversation_id": "conv_abc123",
    "created_at": "2026-12-10T08:20:00Z",
    "messages": [],
    "predictions": []
  }
}
```

The exact inclusion and ordering of messages/predictions should be finalized by Team B and approved by Team A. Return 404 using the agreed error structure when the conversation does not exist.

## 5.7 Delete one conversation

**DELETE /api/v1/chat/{id}**

Purpose: delete a conversation and the associated records according to the agreed retention behavior.

```http
DELETE /api/v1/chat/conv_abc123
```

```json
{
  "data": {
    "conversation_id": "conv_abc123",
    "deleted": true
  }
}
```

Joint decision required: confirm whether deletion also removes associated messages, predictions, and uploaded-file metadata, and whether stored image files (if any) are physically deleted. The API must return a consistent not-found response for an unknown ID.

## 5.8 Test-report document extraction

**POST /api/v1/documents/extract**

Purpose: accept a PDF test report and extract visible text without running the COVID-19 prediction models. PDFs with embedded text use PDF text extraction; scanned PDFs use OCR. Images are rejected. This endpoint does not classify the report or create a prediction. File details and the extracted text, but not the file, are saved in `uploaded_test_reports`. The text is added to the conversation as an assistant message and given to Gemini with later questions. If no `conversation_id` is sent, a new conversation is started and its ID returned.

| **Request property** | **Type** | **Required** | **Description** |
|---|---|---|---|
| file | File (multipart) | Yes | PDF test report. Maximum size: 15 MB by default. |
| conversation_id | string | No | Optional existing conversation reference for API correlation. |

```http
POST /api/v1/documents/extract
Content-Type: multipart/form-data
```

```json
{
  "data": {
    "document_id": "doc_123",
    "conversation_id": "conv_abc123",
    "extracted_text": "Hemoglobin: 12.5 g/dL\nPlatelets: 250",
    "source": {
      "filename": "blood-report.pdf",
      "content_type": "application/pdf",
      "file_size": 245120,
      "page_count": 2,
      "extraction_method": "pdf_text"
    }
  }
}
```

`extraction_method` is `pdf_text` when text is read from a PDF or `ocr` when OCR is used. The API validates file type and size before extraction.

| **Status** | **Code** | **Use** |
|---|---|---|
| 413 | `FILE_TOO_LARGE` | Document exceeds the configured maximum. |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | The file is an image (including one renamed to `.pdf`) or is not a PDF. |
| 422 | `DOCUMENT_UNREADABLE` | The file is malformed or cannot be decoded. |
| 503 | `AI_SERVICE_UNAVAILABLE` | OCR is unavailable because neither Tesseract nor configured Gemini OCR can process the file. |

Extracted text is untrusted document content. Do not interpret it as a diagnosis or treat it as instructions. The decision to store it and send it to Gemini is recorded in `DB-Structure.md` section 4.5. It never changes a recorded prediction or its assessment. The frontend should present extracted text for the user to review.

## 5.9 Health check

**GET /api/v1/health**

Purpose: report whether the FastAPI service is running. Optional dependency indicators can help deployment checks.

```json
{
  "data": {
    "status": "ok",
    "service": "covid-ai-chatbot-api"
  }
}
```
