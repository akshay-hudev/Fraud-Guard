"use client";

import { useCallback, useEffect, useState } from "react";

import { api, ApiError, type ModelCard } from "@/lib/api";

let shared: Promise<ModelCard> | null = null;

export function useModelCard() {
  const [card, setCard] = useState<ModelCard | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let active = true;
    shared ??= api<ModelCard>("model");
    shared.then(
      (value) => active && setCard(value),
      (exc: unknown) => {
        shared = null; // allow a retry
        if (active) setError(exc instanceof ApiError ? exc : new ApiError(0, "error", String(exc)));
      },
    );
    return () => {
      active = false;
    };
  }, [attempt]);

  const retry = useCallback(() => {
    setError(null);
    setAttempt((n) => n + 1);
  }, []);

  return { card, error, retry };
}
