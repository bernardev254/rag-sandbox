"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { getApiBaseUrl, getStoredUserId, setStoredUserId } from "@/lib/api/client";

export function AppShell({ children }: { children: React.ReactNode }) {
  const [userId, setUserId] = useState("local-admin");
  const [editing, setEditing] = useState(false);
  const [draftUserId, setDraftUserId] = useState("local-admin");
  const [apiUrl, setApiUrl] = useState("");

  useEffect(() => {
    const stored = getStoredUserId();
    setUserId(stored);
    setDraftUserId(stored);
    setApiUrl(getApiBaseUrl());
  }, []);

  function saveIdentity() {
    const next = draftUserId.trim() || "local-admin";
    setStoredUserId(next);
    setUserId(next);
    setEditing(false);
    window.location.reload();
  }

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <Link href="/" className="flex items-center gap-2">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-sm font-bold text-white">RS</span>
            <span className="text-lg font-semibold tracking-tight">RAG Sandbox</span>
          </Link>
          <div className="flex items-center gap-2 text-xs">
            <span className="rounded-full bg-amber-50 px-2.5 py-1 font-medium text-amber-800 ring-1 ring-inset ring-amber-200">
              Dev identity
            </span>
            {editing ? (
              <div className="flex items-center gap-1">
                <input
                  value={draftUserId}
                  onChange={(event) => setDraftUserId(event.target.value)}
                  className="w-36 rounded-md border border-slate-300 px-2 py-1"
                  aria-label="Development user ID"
                />
                <button onClick={saveIdentity} className="rounded-md bg-slate-900 px-2 py-1 font-medium text-white">
                  Save
                </button>
              </div>
            ) : (
              <button onClick={() => setEditing(true)} className="rounded-md border border-slate-300 px-2 py-1 font-medium text-slate-700">
                {userId}
              </button>
            )}
          </div>
        </div>
        <div className="border-t border-slate-100 bg-slate-50 px-4 py-1.5 text-[11px] text-slate-500 sm:px-6">
          Development identity only. Roles come from server-side DEV_* configuration, never the browser. Production must use a trusted gateway. API: {apiUrl || "…"}
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6">{children}</main>
    </div>
  );
}
