"use client";

import { ChevronDown } from "lucide-react";
import { useState, type FormEvent } from "react";

interface NotesPanelProps {
  initialNotes: string | null;
  onSave: (notes: string) => Promise<void>;
  disabled?: boolean;
}

export function NotesPanel({ initialNotes, onSave, disabled = false }: NotesPanelProps) {
  const [notes, setNotes] = useState(initialNotes ?? "");
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setSaved(false);
    setError(null);
    try {
      await onSave(notes.trim());
      setSaved(true);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Notes could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <details className="notes-panel" open>
      <summary>Supervisor notes <ChevronDown aria-hidden="true" /></summary>
      <form className="notes-content" onSubmit={submit}>
        <label htmlFor="supervisor-notes">Supervisor notes</label>
        <textarea
          id="supervisor-notes"
          value={notes}
          onChange={(event) => {
            setNotes(event.target.value);
            setSaved(false);
          }}
          placeholder="Add internal context or evaluate the AI’s handling"
          disabled={busy || disabled}
        />
        <button className="secondary-action" type="submit" disabled={busy || disabled}>
          Save notes
        </button>
        {saved && <p className="save-confirmation" role="status">Notes saved.</p>}
        {error && <p className="inline-error" role="alert">{error}</p>}
      </form>
    </details>
  );
}
