"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { api as apiClient, ApiClientError, isMockApi } from "@/services";
import { describeError } from "@/services/error-message";
import type {
  ChatMessage,
  Conversation,
  CovidScreeningState,
  PredictionResult,
} from "@/types/api";
import { ImageUpload } from "@/components/image-upload";
import { DocumentUpload } from "@/components/document-upload";
import { MessageComposer } from "@/components/message-composer";
import { MessageList } from "@/components/message-list";
import { ResultsPanel } from "@/components/results-panel";

const welcomeMessage: ChatMessage = {
  message_id: "welcome",
  role: "assistant",
  message: "Hi! How can I help you today?",
  created_at: new Date(0).toISOString(),
};

const followUpQuestions = [
  "Can you explain this result?",
  "What should I do next?",
  "What are the limitations of this result?",
];

const followUpAnswers = ["Yes", "No", "Not sure"];
const symptomAnswers = ["yes", "no", "not sure"];
const inactiveScreening: CovidScreeningState = {
  active: false,
  status: null,
  answer_type: null,
  question_index: null,
};

export function ChatWorkspace({ conversationId: initialConversationId }: { conversationId?: string }) {
  const router = useRouter();
  const [conversationId, setConversationId] = useState(initialConversationId);
  // Kept in display order. New messages are appended, never re-sorted by time: the user's
  // message has the browser's clock and the reply the server's, and the two can differ.
  const [messages, setMessages] = useState<ChatMessage[]>(initialConversationId ? [] : [welcomeMessage]);
  const [predictions, setPredictions] = useState<PredictionResult[]>([]);
  const [screening, setScreening] = useState<CovidScreeningState>(inactiveScreening);
  const [loadedConversationId, setLoadedConversationId] = useState<string | null>(initialConversationId ? null : "");
  const loadingHistory = Boolean(initialConversationId && loadedConversationId !== initialConversationId);
  const [pending, setPending] = useState<"reply" | "image" | "document" | "screening" | null>(null);
  const busy = pending !== null || loadingHistory;
  const [error, setError] = useState("");
  const [notFound, setNotFound] = useState(false);

  const answering = predictions.at(-1)?.assessment?.level === "questions";

  const showConversation = useCallback((conversation: Conversation) => {
    // Saved messages all carry the server's clock, so their times can be compared. Older
    // messages may share a time with their reply; then the user's question goes first.
    setMessages([...conversation.messages].sort((a, b) =>
      a.created_at.localeCompare(b.created_at)
      || Number(a.role !== "user") - Number(b.role !== "user")));
    setScreening(conversation.covid_symptom_screening ?? inactiveScreening);
    // The service may list results newest first; keep the newest last, as new uploads are appended.
    setPredictions([...(conversation.predictions ?? [])].sort((a, b) => a.created_at.localeCompare(b.created_at)));
  }, []);

  /** Picks up what the service added by itself, such as its message about a new result. */
  const refresh = useCallback(async (id: string) => {
    try {
      showConversation(await apiClient.getConversation(id));
    } catch {
      // The reply or result is already on screen; the next load catches up.
    }
  }, [showConversation]);

  useEffect(() => {
    if (!initialConversationId) return;
    let active = true;
    apiClient.getConversation(initialConversationId)
      .then((conversation) => {
        if (!active) return;
        setConversationId(conversation.conversation_id);
        showConversation(conversation);
      })
      .catch((cause: unknown) => {
        if (!active) return;
        setError(describeError(cause, "This conversation could not be loaded."));
        setNotFound(cause instanceof ApiClientError && cause.status === 404);
      })
      .finally(() => { if (active) setLoadedConversationId(initialConversationId); });
    return () => { active = false; };
  }, [initialConversationId, showConversation]);

  const sendMessage = useCallback(async (message: string) => {
    setPending("reply");
    setError("");
    const optimistic: ChatMessage = {
      message_id: `pending-${Date.now()}`,
      role: "user",
      message,
      created_at: new Date().toISOString(),
    };
    setMessages((current) => [...current, optimistic]);
    try {
      const reply = await apiClient.sendMessage({
        message,
        conversation_id: conversationId,
        prediction_id: predictions.at(-1)?.prediction_id,
      });
      setConversationId(reply.conversation_id);
      setMessages((current) => [
        ...current.filter((item) => item.message_id !== optimistic.message_id),
        { ...optimistic, message_id: `user-${reply.message_id}` },
        { message_id: reply.message_id, role: "assistant", message: reply.message, created_at: reply.created_at },
      ]);
      if (answering || reply.prediction_id) await refresh(reply.conversation_id);
      if (!initialConversationId) router.replace(`/chat/${encodeURIComponent(reply.conversation_id)}`);
      return true;
    } catch (cause: unknown) {
      setMessages((current) => current.filter((item) => item.message_id !== optimistic.message_id));
      setError(describeError(cause, "Your message could not be sent."));
      return false;
    } finally {
      setPending(null);
    }
  }, [answering, conversationId, initialConversationId, predictions, refresh, router]);

  const startScreening = useCallback(async () => {
    setPending("screening");
    setError("");
    try {
      const result = await apiClient.startCovidSymptomScreening(conversationId);
      setConversationId(result.conversation_id);
      setScreening(result.screening);
      // Resuming a screen returns its last question again; show it once, as the newest message.
      setMessages((current) => [
        ...current.filter((item) => item.message_id !== result.assistant_message.message_id),
        result.assistant_message,
      ]);
      if (!initialConversationId) router.replace(`/chat/${encodeURIComponent(result.conversation_id)}`);
    } catch (cause: unknown) {
      setError(describeError(cause, "The symptom screen could not be started."));
    } finally {
      setPending(null);
    }
  }, [conversationId, initialConversationId, router]);

  const answerScreening = useCallback(async (answer: string) => {
    if (!conversationId) return;
    setPending("screening");
    setError("");
    try {
      const result = await apiClient.answerCovidSymptomScreening(conversationId, answer);
      setScreening(result.screening);
      setMessages((current) => [
        ...current,
        ...(result.user_message ? [result.user_message] : []),
        result.assistant_message,
      ]);
      const prediction = result.prediction;
      if (prediction) {
        setPredictions((current) => [...current, prediction]);
      }
    } catch (cause: unknown) {
      setError(describeError(cause, "Your answer could not be submitted."));
    } finally {
      setPending(null);
    }
  }, [conversationId]);

  const uploadImage = useCallback(async (file: File) => {
    setPending("image");
    setError("");
    try {
      const result = await apiClient.predictImage(file, conversationId);
      setPredictions((current) => [...current, result]);
      if (result.conversation_id) {
        setConversationId(result.conversation_id);
        if (initialConversationId) await refresh(result.conversation_id);
        else router.replace(`/chat/${encodeURIComponent(result.conversation_id)}`);
      }
    } catch (cause: unknown) {
      setError(describeError(cause, "The image could not be processed."));
    } finally {
      setPending(null);
    }
  }, [conversationId, initialConversationId, refresh, router]);

  const uploadDocument = useCallback(async (file: File) => {
    setPending("document");
    setError("");
    try {
      const result = await apiClient.extractDocument(file, conversationId);
      setMessages((current) => [
        ...current,
        {
          message_id: `document-${result.document_id}`,
          role: "assistant",
          message: result.extracted_text
            ? `Extracted text from ${result.source.filename}:\n\n${result.extracted_text}`
            : `No text could be extracted from ${result.source.filename}.`,
          message_type: "guidance",
          created_at: new Date().toISOString(),
        },
      ]);
      if (result.conversation_id) {
        setConversationId(result.conversation_id);
        if (initialConversationId) await refresh(result.conversation_id);
        else router.replace(`/chat/${encodeURIComponent(result.conversation_id)}`);
      }
    } catch (cause: unknown) {
      setError(describeError(cause, "The test report could not be processed."));
    } finally {
      setPending(null);
    }
  }, [conversationId, initialConversationId, refresh, router]);

  return (
    <section className="chat-shell" aria-labelledby="chat-title">
      <header className="chat-heading">
        <span className="eyebrow">COVID-19 information</span>
        <h1 id="chat-title">How can I help?</h1>
        <p>Ask a question, or add an image to request a model result.</p>
        {isMockApi && (
          <p className="demo-notice">Demo mode: replies and model results are sample data, not real predictions.</p>
        )}
      </header>
      <div className="chat-layout">
        <section className="chat-card" aria-label="Chat with health agent">
          <div className="chat-card-header">
            <span className="assistant-avatar" aria-hidden="true">✳</span>
            <div><strong>COVID-19 information agent</strong><small>Replies may take a moment</small></div>
          </div>
          <MessageList messages={messages} loading={loadingHistory} />
          {!loadingHistory && (
            <section className="screening-control" aria-labelledby="screening-title">
              <h2 id="screening-title">COVID symptom screen</h2>
              {screening.active ? (
                <>
                  <p>Question {(screening.question_index ?? 0) + 1} of 9</p>
                  {screening.answer_type === "yes_no" && (
                    <p>&quot;Not sure&quot; is counted as &quot;No&quot; for this research screen.</p>
                  )}
                  <div className="follow-up-options">
                    {(screening.answer_type === "gender" ? ["male", "female"] : symptomAnswers).map((answer) => (
                      <button
                        key={answer}
                        type="button"
                        disabled={busy || notFound}
                        onClick={() => { void answerScreening(answer); }}
                      >
                        {answer.charAt(0).toUpperCase() + answer.slice(1)}
                      </button>
                    ))}
                    <button
                      type="button"
                      disabled={busy || notFound}
                      onClick={() => { void answerScreening("stop"); }}
                    >
                      Stop screen
                    </button>
                  </div>
                </>
              ) : (
                <button
                  type="button"
                  disabled={busy || notFound}
                  onClick={() => { void startScreening(); }}
                >
                  Start symptom screen
                </button>
              )}
            </section>
          )}
          {!loadingHistory && predictions.length > 0 && (
            <section className="follow-up-questions" aria-labelledby="follow-up-title">
              <h2 id="follow-up-title">{answering ? "Your answer" : "Ask a follow-up"}</h2>
              <div className="follow-up-options">
                {(answering ? followUpAnswers : followUpQuestions).map((question) => (
                  <button
                    key={question}
                    type="button"
                    disabled={busy || notFound}
                    onClick={() => { void sendMessage(question); }}
                  >
                    {question}
                  </button>
                ))}
              </div>
            </section>
          )}
          {pending && (
            <p className="activity-indicator" role="status">
              {pending === "reply"
                ? "Agent is replying…"
                : pending === "document"
                  ? "Extracting test report text…"
                  : pending === "screening"
                    ? "Updating symptom screen…"
                  : "Analyzing image…"}
            </p>
          )}
          {error && (
            <div className="error-banner">
              <p role="alert">{error}</p>
              {notFound && <Link href="/chat">Start a new conversation</Link>}
              <button type="button" aria-label="Dismiss error" onClick={() => setError("")}>×</button>
            </div>
          )}
          <div className="upload-rows">
            <ImageUpload disabled={busy || notFound} onUpload={uploadImage} />
            <DocumentUpload disabled={busy || notFound} onUpload={uploadDocument} />
          </div>
          <MessageComposer disabled={busy || notFound} onSend={sendMessage} />
        </section>
        <ResultsPanel predictions={predictions} />
      </div>
      <p className="chat-footer">Do not use this agent for emergencies. Contact your local emergency service if you need urgent help.</p>
    </section>
  );
}
