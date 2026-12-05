"use client";

import { Upload } from "lucide-react";
import { useRef, useState, type DragEvent } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** File picker that also accepts a dropped file. Keyboard users use the button. */
export function CsvDrop({ onFile, disabled, label }: { onFile: (file: File) => void; disabled?: boolean; label: string }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [name, setName] = useState<string | null>(null);

  const take = (file: File | undefined) => {
    if (!file) return;
    setName(file.name);
    onFile(file);
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (!disabled) take(e.dataTransfer.files[0]);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={cn(
        "flex flex-col items-center gap-3 rounded-lg border border-dashed px-6 py-8 text-center transition-colors",
        over && "border-primary bg-muted",
      )}
    >
      <Upload className="text-muted-foreground size-6" aria-hidden />
      <p className="text-sm">Drop a CSV file here, or</p>
      <input
        ref={input}
        aria-label={label}
        type="file"
        accept=".csv,text/csv"
        className="sr-only"
        tabIndex={-1}
        onChange={(e) => {
          take(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      <Button type="button" variant="outline" disabled={disabled} onClick={() => input.current?.click()}>
        Choose a file
      </Button>
      {name && <p className="text-muted-foreground text-xs">Last file: {name}</p>}
      <p className="text-muted-foreground text-xs">
        One row per provider, a column for each of the 17 features, optional provider_id. Up to 2 MB and 5,000 rows.
      </p>
    </div>
  );
}

/** Minimal parser for unquoted numeric CSVs such as the samples; used only to re-send a row for its explanation. */
export async function parseRows(file: File): Promise<Record<string, string>[] | null> {
  const text = (await file.text()).replace(/^﻿/, "");
  if (text.includes('"')) return null;
  const [header, ...lines] = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  if (!header) return null;
  const cols = header.split(",").map((c) => c.trim());
  return lines.map((line) => {
    const cells = line.split(",");
    return Object.fromEntries(cols.map((c, i) => [c, (cells[i] ?? "").trim()]));
  });
}
