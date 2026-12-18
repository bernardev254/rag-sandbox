import Link from "next/link";

export function PageLoading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-8 text-sm text-slate-600">
      <span className="inline-flex items-center gap-2">
        <span className="h-3 w-3 animate-pulse rounded-full bg-slate-400" />
        {label}
      </span>
    </div>
  );
}

export function ErrorState({
  title = "Something went wrong",
  message,
  code,
  requestId,
  onRetry,
  backHref,
  backLabel,
}: {
  title?: string;
  message: string;
  code?: string;
  requestId?: string | null;
  onRetry?: () => void;
  backHref?: string;
  backLabel?: string;
}) {
  return (
    <div className="rounded-xl border border-rose-200 bg-rose-50 p-6">
      <h2 className="font-semibold text-rose-900">{title}</h2>
      <p className="mt-1 text-sm text-rose-800">{message}</p>
      {code ? <p className="mt-2 text-xs text-rose-700">Code: {code}{requestId ? ` · Request: ${requestId}` : ""}</p> : null}
      <div className="mt-4 flex flex-wrap gap-2">
        {onRetry ? (
          <button onClick={onRetry} className="rounded-md bg-rose-900 px-3 py-1.5 text-sm font-medium text-white">
            Try again
          </button>
        ) : null}
        {backHref ? (
          <Link href={backHref} className="rounded-md border border-rose-300 px-3 py-1.5 text-sm font-medium text-rose-900">
            {backLabel ?? "Go back"}
          </Link>
        ) : null}
      </div>
    </div>
  );
}

export function EmptyState({ title, description, action }: { title: string; description: string; action?: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center">
      <h2 className="font-semibold text-slate-900">{title}</h2>
      <p className="mx-auto mt-1 max-w-lg text-sm text-slate-600">{description}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}
