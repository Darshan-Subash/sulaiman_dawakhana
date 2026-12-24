"use client";

import { useRef, useState } from "react";

const REPORT_TYPE = "application/pdf";
/** Images stay selectable so that choosing one explains why it is refused. */
const SELECTABLE_TYPES = `${REPORT_TYPE},image/*`;
const IMAGE_ISSUE =
  "Images are not accepted as a test report. Please upload the report as a PDF. " +
  "For a chest X-ray, use the Add image button.";
const MAX_DOCUMENT_BYTES = 15 * 1024 * 1024;

export function DocumentUpload({
  disabled,
  onUpload,
}: {
  disabled?: boolean;
  onUpload: (file: File) => Promise<void>;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [fileName, setFileName] = useState("");
  const [issue, setIssue] = useState("");

  async function selectFile(file?: File) {
    setIssue("");
    if (!file) return;
    if (file.type.startsWith("image/")) {
      setIssue(IMAGE_ISSUE);
      return;
    }
    if (file.type !== REPORT_TYPE) {
      setIssue("Choose a PDF test report.");
      return;
    }
    if (file.size > MAX_DOCUMENT_BYTES) {
      setIssue("Choose a test report smaller than 15 MB.");
      return;
    }
    setFileName(file.name);
    await onUpload(file);
  }

  return (
    <div className="upload-row">
      <input
        ref={inputRef}
        type="file"
        accept={SELECTABLE_TYPES}
        aria-label="Choose a test report"
        disabled={disabled}
        onChange={(event) => {
          void selectFile(event.target.files?.[0]);
          event.target.value = "";
        }}
      />
      <button type="button" disabled={disabled} onClick={() => inputRef.current?.click()}>
        + Add test report
      </button>
      {issue
        ? <span className="upload-issue" role="alert">{issue}</span>
        : <span>{fileName || "PDF only"}</span>}
    </div>
  );
}
