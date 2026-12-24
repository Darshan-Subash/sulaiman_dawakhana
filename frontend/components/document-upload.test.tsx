// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DocumentUpload } from "@/components/document-upload";

afterEach(cleanup);

describe("DocumentUpload", () => {
  it("rejects unsupported document types", () => {
    const onUpload = vi.fn().mockResolvedValue(undefined);
    render(<DocumentUpload onUpload={onUpload} />);

    const input = screen.getByLabelText("Choose a test report");
    fireEvent.change(input, {
      target: { files: [new File(["text"], "report.txt", { type: "text/plain" })] },
    });

    expect(onUpload).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toContain("PDF");
  });

  it.each(["image/png", "image/jpeg", "image/heic"])("shows an error for an image (%s)", (type) => {
    const onUpload = vi.fn().mockResolvedValue(undefined);
    render(<DocumentUpload onUpload={onUpload} />);

    fireEvent.change(screen.getByLabelText("Choose a test report"), {
      target: { files: [new File(["x"], "report", { type })] },
    });

    expect(onUpload).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toContain("Images are not accepted");
  });

  it("uploads a PDF", () => {
    const onUpload = vi.fn().mockResolvedValue(undefined);
    render(<DocumentUpload onUpload={onUpload} />);

    fireEvent.change(screen.getByLabelText("Choose a test report"), {
      target: { files: [new File(["x"], "report.pdf", { type: "application/pdf" })] },
    });

    expect(onUpload).toHaveBeenCalledOnce();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
