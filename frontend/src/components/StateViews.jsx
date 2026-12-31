import { AlertTriangle, Inbox, Loader2, RefreshCw } from 'lucide-react'

export function LoadingState({ message = 'Loading live data from backend...' }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-6 py-16 text-center shadow-sm">
      <Loader2 className="h-8 w-8 animate-spin text-blue-600" />
      <p className="mt-3 text-sm font-medium text-slate-600">{message}</p>
    </div>
  )
}

export function ErrorBanner({ error, onRetry }) {
  const title = typeof error === 'object' ? error.title : 'Request Failed'
  const message = typeof error === 'object' ? error.message : String(error)
  const details = typeof error === 'object' && Array.isArray(error.details) ? error.details : []

  return (
    <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-rose-900 shadow-sm" role="alert">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-semibold">{title}</p>
          <p className="mt-1 text-sm text-rose-800">{message}</p>
          {details.length > 0 && (
            <ul className="mt-2 list-inside list-disc space-y-1 text-xs text-rose-700">
              {details.map((detail, idx) => (
                <li key={idx}>{detail}</li>
              ))}
            </ul>
          )}
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 ring-1 ring-inset ring-rose-300 transition-colors hover:bg-rose-100"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

export function EmptyState({ title = 'No data available', description = 'There is nothing to display right now.' }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-14 text-center">
      <Inbox className="h-8 w-8 text-slate-400" />
      <p className="mt-3 text-sm font-semibold text-slate-700">{title}</p>
      <p className="mt-1 max-w-md text-xs text-slate-500">{description}</p>
    </div>
  )
}
