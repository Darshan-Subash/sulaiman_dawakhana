export type ApiEnvelope<T> = { data: T };

export type ApiErrorDetail = { field?: string | null; issue: string };

export type ApiErrorBody = {
  error: {
    code: string;
    message: string;
    details?: ApiErrorDetail[];
    request_id?: string;
  };
};

export type ChatRole = "user" | "assistant";
export type MessageType = "text" | "prediction" | "guidance";
export type PredictionInputType = "image" | "text" | "symptom";
export type ScreeningAnswerType = "yes_no" | "gender";
export type ScreeningStatus = "in_progress" | "completed" | "cancelled";
export type CovidScreeningState = {
  active: boolean;
  status: ScreeningStatus | null;
  answer_type: ScreeningAnswerType | null;
  question_index: number | null;
};

export type ChatMessage = {
  message_id: string;
  role: ChatRole;
  message: string;
  message_type?: MessageType;
  prediction_id?: string | null;
  created_at: string;
};

export type AssessmentLevel =
  | "covid" | "reports" | "questions" | "unclear" | "urgent" | "test_soon" | "watch" | "other"
  | "symptom_screen_positive" | "symptom_screen_negative" | "symptom_screen_inconclusive" | "symptom_screen_unclear";

/** What to tell the user about a result, decided by the backend's confidence bands. */
export type Assessment = { level: AssessmentLevel; title: string; message: string };

export type PredictionResult = {
  prediction_id: string;
  conversation_id: string | null;
  model_type: PredictionInputType;
  prediction: string;
  confidence?: number | null;
  guidance?: string | null;
  assessment?: Assessment;
  /** Blood values the text model ran without; it fills each with its training median. */
  missing_fields?: string[];
  /** Set when a missing value matters to the model, saying the result could be more accurate with it. */
  missing_values_note?: string | null;
  created_at: string;
};

export type ChatReply = {
  conversation_id: string;
  message_id: string;
  role: "assistant";
  message: string;
  created_at: string;
  /** Set when the assistant recorded a new model result in this reply. */
  prediction_id?: string | null;
};

export type Conversation = {
  conversation_id: string;
  created_at?: string;
  messages: ChatMessage[];
  predictions?: PredictionResult[];
  covid_symptom_screening?: CovidScreeningState;
};

export type CovidScreeningResponse = {
  conversation_id: string;
  assistant_message: ChatMessage;
  user_message?: ChatMessage;
  screening: CovidScreeningState;
  prediction?: PredictionResult | null;
};

export type History = {
  conversation_id: string;
  messages: ChatMessage[];
};

export type DeleteConversationResult = {
  conversation_id: string;
  deleted: boolean;
};

export type HealthStatus = { status: string; service: string };

export type ExtractedDocument = {
  document_id: string;
  conversation_id: string | null;
  extracted_text: string;
  source: {
    filename: string;
    content_type: string;
    file_size: number;
    page_count: number;
    extraction_method: "pdf_text" | "ocr";
  };
};
