import type { PredictionResult } from "@/types/api";

export function PredictionCard({ prediction }: { prediction: PredictionResult }) {
  const { assessment } = prediction;
  if (assessment) {
    return (
      <article className="prediction-card" aria-label="Model result">
        <h3>
          {prediction.model_type === "image"
            ? "Chest X-ray check"
            : prediction.model_type === "symptom"
              ? "COVID symptom screen"
              : "Blood test check"}
        </h3>
        <p><strong>{assessment.title}</strong></p>
        <p>{assessment.message}</p>
        {typeof prediction.confidence === "number" && (
          <>
            <p className="medical-note">Model score: {Math.round(prediction.confidence * 100)}%</p>
            <p className="medical-note">
              This is a rough score from the model, not the chance that you have COVID-19.
            </p>
          </>
        )}
        {prediction.missing_values_note && (
          <p className="medical-note missing-values-note">{prediction.missing_values_note}</p>
        )}
      </article>
    );
  }

  return (
    <article className="prediction-card" aria-label="Model result">
      <h3>
        {prediction.model_type === "image"
          ? "Image model result"
          : prediction.model_type === "symptom"
            ? "COVID symptom screen"
            : "Text model result"}
      </h3>
      <p><strong>Result:</strong> {prediction.prediction}</p>
      {typeof prediction.confidence === "number" && (
        <p><strong>Model confidence value:</strong> {prediction.confidence}</p>
      )}
      {prediction.guidance && <p>{prediction.guidance}</p>}
      {prediction.missing_values_note && (
        <p className="medical-note missing-values-note">{prediction.missing_values_note}</p>
      )}
      {prediction.model_type === "text" && (
        <p className="medical-note">A negative result cannot rule out COVID-19. The prior evaluation missed about 40% of positive cases; those metrics have not been reproduced for this artifact.</p>
      )}
      <p className="medical-note">Research model output only. It is not a diagnosis or a substitute for professional care.</p>
    </article>
  );
}
