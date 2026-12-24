// @vitest-environment jsdom
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatWorkspace } from "@/components/chat-workspace";
import { ApiClientError, type ApiClient } from "@/services/api-client";
import { createMockApiClient } from "@/services/mock-api-client";
import { phase0Fixtures } from "@/fixtures/phase0";
import type { ApiErrorBody } from "@/types/api";

// The workspace talks to whichever client `@/services` exports; tests swap in the
// in-memory Phase 0 mock (no backend) and override single methods where needed.
const holder = vi.hoisted(() => ({ api: undefined as unknown as ApiClient, demo: false }));

vi.mock("@/services", async () => {
  const { ApiClientError } = await import("@/services/api-client");
  const api = new Proxy({}, { get: (_target, key) => holder.api[key as keyof ApiClient] });
  return { api, ApiClientError, get isMockApi() { return holder.demo; } };
});

vi.mock("next/navigation", () => ({ useRouter: () => ({ replace: vi.fn() }) }));

const never = () => new Promise<never>(() => {});

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function fixtureError(status: number, fixture: ApiErrorBody) {
  return new ApiClientError(
    fixture.error.message,
    status,
    fixture.error.code,
    fixture.error.request_id,
    fixture.error.details,
  );
}

beforeEach(() => {
  holder.api = createMockApiClient({ latencyMs: 0 });
  holder.demo = false;
});

async function typeMessage(text: string) {
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "Your message" }), `${text}{Enter}`);
  return user;
}

describe("ChatWorkspace", () => {
  it("opens with a neutral greeting without assuming the user is unwell", () => {
    render(<ChatWorkspace />);

    expect(screen.getByText("Hi! How can I help you today?")).toBeTruthy();
  });

  it.each([
    ["behind", "2020-01-01T00:00:00.000Z"],
    ["ahead of", "2099-01-01T00:00:00.000Z"],
  ])("shows each reply below its question when the server clock is %s the browser's", async (_label, serverTime) => {
    let count = 0;
    holder.api.sendMessage = async () => {
      count += 1;
      return {
        conversation_id: "conv_1",
        message_id: `reply_${count}`,
        role: "assistant",
        message: `Answer ${count}`,
        created_at: serverTime,
      };
    };
    render(<ChatWorkspace />);

    await typeMessage("Question 1");
    await screen.findByText("Answer 1");
    await typeMessage("Question 2");
    await screen.findByText("Answer 2");

    const shown = within(screen.getByRole("log")).getAllByText(/^(Hi!|Question|Answer)/).map((item) => item.textContent);
    expect(shown).toEqual([
      "Hi! How can I help you today?", "Question 1", "Answer 1", "Question 2", "Answer 2",
    ]);
  });

  it("links a report uploaded first to the conversation used for the next question", async () => {
    const sendMessage = vi.spyOn(holder.api, "sendMessage");
    render(<ChatWorkspace />);

    const user = userEvent.setup();
    await user.upload(
      screen.getByLabelText("Choose a test report"),
      new File(["report"], "report.pdf", { type: "application/pdf" }),
    );
    expect(await screen.findByText(/Hemoglobin 12.5 g\/dL/)).toBeTruthy();
    await typeMessage("What does my report say?");

    expect(sendMessage.mock.calls[0][0].conversation_id).toMatch(/^conv_/);
  });

  it("keeps the report text on screen after the open conversation reloads", async () => {
    const id = phase0Fixtures.conversation.conversation_id;
    const getConversation = vi.spyOn(holder.api, "getConversation");
    render(<ChatWorkspace conversationId={id} />);
    await screen.findByText(phase0Fixtures.conversation.messages[0].message);

    await userEvent.setup().upload(
      screen.getByLabelText("Choose a test report"),
      new File(["report"], "report.pdf", { type: "application/pdf" }),
    );

    await vi.waitFor(() => expect(getConversation).toHaveBeenCalledTimes(2));
    expect(await screen.findByText(/Hemoglobin 12.5 g\/dL/)).toBeTruthy();
  });

  it("shows a loading state while fixture conversation history is being fetched", () => {
    const history = deferred<typeof phase0Fixtures.conversation>();
    holder.api.getConversation = () => history.promise;

    render(<ChatWorkspace conversationId={phase0Fixtures.conversation.conversation_id} />);

    expect(screen.getByRole("status").textContent).toMatch(/Loading conversation/);
    expect(screen.queryByText(phase0Fixtures.conversation.messages[0].message)).toBeNull();
  });

  it("renders fixture messages and predictions after conversation history loads", async () => {
    holder.api.getConversation = async () => phase0Fixtures.conversation;

    render(<ChatWorkspace conversationId={phase0Fixtures.conversation.conversation_id} />);

    expect(await screen.findByText(phase0Fixtures.conversation.messages[0].message)).toBeTruthy();
    expect(screen.getByText(phase0Fixtures.conversation.messages[1].message)).toBeTruthy();
    expect(screen.getByText("2026-12-10 08:39 UTC")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Model results" }).textContent)
      .toContain("Image model result");
    expect(screen.getByRole("heading", { name: "Ask a follow-up" })).toBeTruthy();
  });

  it("shows the user's question before a reply saved at the same time", async () => {
    const at = "2026-12-23T17:10:00.000Z";
    holder.api.getConversation = async () => ({
      ...phase0Fixtures.conversation,
      predictions: [],
      messages: [
        { message_id: "m_reply", role: "assistant", message: "Answer A", created_at: at },
        { message_id: "m_question", role: "user", message: "Question A", created_at: at },
      ],
    });

    render(<ChatWorkspace conversationId={phase0Fixtures.conversation.conversation_id} />);

    await screen.findByText("Answer A");
    const shown = within(screen.getByRole("log")).getAllByText(/^(Question|Answer) A$/).map((item) => item.textContent);
    expect(shown).toEqual(["Question A", "Answer A"]);
  });

  it("shows a validation error and restores the unsent draft from the fixture", async () => {
    holder.api.sendMessage = () => Promise.reject(fixtureError(422, phase0Fixtures.validationError));
    render(<ChatWorkspace />);

    await typeMessage("Is fever a symptom?");

    expect((await screen.findByRole("alert")).textContent)
      .toBe(phase0Fixtures.validationError.error.message);
    expect((screen.getByRole("textbox", { name: "Your message" }) as HTMLTextAreaElement).value)
      .toBe("Is fever a symptom?");
  });

  it("shows a safe server-error state without leaking fixture diagnostics", async () => {
    holder.api.sendMessage = () => Promise.reject(fixtureError(503, phase0Fixtures.serverError));
    render(<ChatWorkspace />);

    await typeMessage("Is fever a symptom?");

    expect((await screen.findByRole("alert")).textContent)
      .toBe("The agent is temporarily unavailable. Please try again in a moment.");
    expect(screen.queryByText(phase0Fixtures.serverError.error.message)).toBeNull();
  });

  it("shows that the agent is replying while the reply is pending", async () => {
    holder.api.sendMessage = never;
    render(<ChatWorkspace />);
    await typeMessage("Is fever a symptom?");

    expect(screen.getByRole("status").textContent).toBe("Agent is replying…");
  });

  it("shows that the image is being analyzed while the result is pending", async () => {
    holder.api.predictImage = never;
    render(<ChatWorkspace />);
    await userEvent.setup().upload(
      screen.getByLabelText("Choose an image to analyze"),
      new File([new Uint8Array(3)], "scan.png", { type: "image/png" }),
    );

    expect(screen.getByRole("status").textContent).toBe("Analyzing image…");
  });

  it("explains a service outage without exposing server details", async () => {
    holder.api.sendMessage = () => Promise.reject(new ApiClientError("Traceback: gemini key", 503, "AI_SERVICE_UNAVAILABLE"));
    render(<ChatWorkspace />);
    await typeMessage("Is fever a symptom?");

    expect((await screen.findByRole("alert")).textContent)
      .toBe("The agent is temporarily unavailable. Please try again in a moment.");
  });

  it("shows which backend credential is missing", async () => {
    holder.api.sendMessage = () => Promise.reject(
      new ApiClientError("GROQ_API_KEY is not configured.", 503, "AI_CONFIGURATION_ERROR"),
    );
    render(<ChatWorkspace />);
    await typeMessage("Is fever a symptom?");

    expect((await screen.findByRole("alert")).textContent)
      .toBe("The AI agent is not configured. Set GROQ_API_KEY in backend/.env.");
  });

  it("lets the user dismiss an error", async () => {
    holder.api.sendMessage = () => Promise.reject(new ApiClientError("Enter a message.", 400, "VALIDATION_ERROR"));
    render(<ChatWorkspace />);
    const user = await typeMessage("Is fever a symptom?");
    await screen.findByRole("alert");

    await user.click(screen.getByRole("button", { name: "Dismiss error" }));

    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("offers a new conversation when the requested one does not exist", async () => {
    render(<ChatWorkspace conversationId="conv_missing" />);

    const link = await screen.findByRole("link", { name: "Start a new conversation" });
    expect(link.getAttribute("href")).toBe("/chat");
  });

  it("asks follow-ups about the newest result when the service lists results newest first", async () => {
    const [older] = phase0Fixtures.conversation.predictions ?? [];
    const newer = { ...older, prediction_id: "pred_newer", created_at: "2026-12-11T08:30:00Z" };
    holder.api.getConversation = async () => ({ ...phase0Fixtures.conversation, predictions: [newer, older] });
    const sendMessage = vi.fn<ApiClient["sendMessage"]>(never);
    holder.api.sendMessage = sendMessage;
    render(<ChatWorkspace conversationId={phase0Fixtures.conversation.conversation_id} />);

    await userEvent.setup().click(await screen.findByRole("button", { name: "Can you explain this result?" }));

    expect(sendMessage.mock.calls[0][0].prediction_id).toBe("pred_newer");
  });

  it("shows a new image result in the results panel next to the chat", async () => {
    render(<ChatWorkspace />);
    await userEvent.setup().upload(
      screen.getByLabelText("Choose an image to analyze"),
      new File([new Uint8Array(3)], "scan.png", { type: "image/png" }),
    );

    const panel = screen.getByRole("region", { name: "Model results" });
    expect(await within(panel).findByText("Image model result")).toBeTruthy();
  });

  it("completes the symptom screen through question controls and shows its result", async () => {
    render(<ChatWorkspace />);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "Start symptom screen" }));
    expect(await screen.findByText(/I can run a short COVID symptom screen/)).toBeTruthy();
    expect(screen.getByText("Question 1 of 9")).toBeTruthy();

    expect(screen.getByText('"Not sure" is counted as "No" for this research screen.')).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Custom answer" })).toBeNull();
    const answers = ["Not sure", "No", "Yes", "No", "No", "No", "Female", "No", "Yes"];
    for (const answer of answers) {
      await user.click(await screen.findByRole("button", { name: answer }));
    }

    expect(await screen.findByText("Symptom screen is inconclusive")).toBeTruthy();
    expect(screen.getByRole("region", { name: "Model results" }).textContent)
      .toContain("COVID symptom screen");
    expect(screen.getByRole("button", { name: "Start symptom screen" })).toBeTruthy();
  });

  it("offers answer buttons while the result depends on follow-up questions, then shows the outcome", async () => {
    const { conversation } = phase0Fixtures;
    const withLevel = (level: "questions" | "watch", title: string) => ({
      ...conversation,
      predictions: [{ ...conversation.predictions![0], assessment: { level, title, message: "Details." } }],
    });
    holder.api.getConversation = vi.fn<ApiClient["getConversation"]>()
      .mockResolvedValueOnce(withLevel("questions", "We're not sure yet"))
      .mockResolvedValue(withLevel("watch", "Keep an eye on how you feel"));
    const sendMessage = vi.fn<ApiClient["sendMessage"]>().mockResolvedValue(phase0Fixtures.chatReply);
    holder.api.sendMessage = sendMessage;
    render(<ChatWorkspace conversationId={conversation.conversation_id} />);

    expect(await screen.findByRole("button", { name: "Not sure" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "What should I do next?" })).toBeNull();
    await userEvent.setup().click(screen.getByRole("button", { name: "No" }));

    expect(sendMessage.mock.calls[0][0].message).toBe("No");
    expect(await screen.findByText("Keep an eye on how you feel")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Not sure" })).toBeNull();
  });

  it("shows a result the assistant recorded from typed blood values, with its answer buttons", async () => {
    const { conversation } = phase0Fixtures;
    const recorded = {
      ...conversation.predictions![0],
      prediction_id: "pred_agent",
      assessment: { level: "questions" as const, title: "We're not sure yet", message: "Details." },
    };
    holder.api.getConversation = vi.fn<ApiClient["getConversation"]>()
      .mockResolvedValueOnce({ ...conversation, predictions: [] })
      .mockResolvedValue({ ...conversation, predictions: [recorded] });
    holder.api.sendMessage = async () => ({ ...phase0Fixtures.chatReply, prediction_id: "pred_agent" });
    render(<ChatWorkspace conversationId={conversation.conversation_id} />);
    await screen.findByText(conversation.messages[0].message);

    await typeMessage("CONFIRM");

    expect(await screen.findByRole("button", { name: "Not sure" })).toBeTruthy();
  });

  it("shows the assistant's message about an image added to an open conversation", async () => {
    const { conversation, imagePrediction } = phase0Fixtures;
    const announcement = { ...conversation.messages[1], message_id: "msg_new", message: "We need a bit more information." };
    holder.api.getConversation = vi.fn<ApiClient["getConversation"]>()
      .mockResolvedValueOnce(conversation)
      .mockResolvedValue({ ...conversation, messages: [...conversation.messages, announcement] });
    holder.api.predictImage = async () => imagePrediction;
    render(<ChatWorkspace conversationId={conversation.conversation_id} />);
    await screen.findByText(conversation.messages[0].message);

    await userEvent.setup().upload(
      screen.getByLabelText("Choose an image to analyze"),
      new File([new Uint8Array(3)], "scan.png", { type: "image/png" }),
    );

    expect(await screen.findByText("We need a bit more information.")).toBeTruthy();
  });

  it("warns that results are sample data only when running on mock data", () => {
    const notice = "Demo mode: replies and model results are sample data, not real predictions.";
    const { unmount } = render(<ChatWorkspace />);
    expect(screen.queryByText(notice)).toBeNull();
    unmount();

    holder.demo = true;
    render(<ChatWorkspace />);
    expect(screen.getByText(notice)).toBeTruthy();
  });
});
