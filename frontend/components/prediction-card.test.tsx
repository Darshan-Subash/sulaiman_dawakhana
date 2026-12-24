// @vitest-environment jsdom
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { PredictionCard } from "./prediction-card";
import type { PredictionResult } from "@/types/api";

const base: PredictionResult = {
  prediction_id: "pred_1",
  conversation_id: "conv_1",
  model_type: "text",
  prediction: "Negative",
  confidence: 0.87,
  guidance: "Use a clinician's assessment.",
  assessment: { level: "watch", title: "Keep an eye on how you feel", message: "Use a clinician's assessment." },
  created_at: "2026-12-23T17:10:00.000Z",
};

const note = "This result was made without your platelets value. If the platelets value is given, "
  + "the accuracy can be higher, because this value holds significance for the model.";

describe("PredictionCard", () => {
  it("says which missing value would make the result more accurate", () => {
    render(<PredictionCard prediction={{ ...base, missing_fields: ["platelets"], missing_values_note: note }} />);

    expect(screen.getByText(note)).toBeTruthy();
  });

  it("shows no note when nothing important was missing", () => {
    render(<PredictionCard prediction={{ ...base, missing_fields: ["mpv"], missing_values_note: null }} />);

    expect(screen.queryByText(/accuracy can be higher/)).toBeNull();
  });
});
