import { CheckCircle2, XCircle, Info, AlertCircle, Sparkles, Loader2 } from 'lucide-react'

export default function PredictionResultCard({ result, onExplain, explainLoading }) {
  const isPurchase = Boolean(result.predicted_revenue)
  const pct = (result.purchase_probability * 100).toFixed(2)
  const thresholdPct = (result.threshold * 100).toFixed(0)

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-start gap-3">
          {isPurchase ? (
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-teal-50 text-teal-600 ring-1 ring-inset ring-teal-500/20">
              <CheckCircle2 className="h-6 w-6" />
            </div>
          ) : (
            <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full bg-slate-100 text-slate-600 ring-1 ring-inset ring-slate-500/20">
              <XCircle className="h-6 w-6" />
            </div>
          )}
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Predicted Outcome
            </p>
            <h3 className={`mt-0.5 text-2xl font-bold ${isPurchase ? 'text-teal-700' : 'text-slate-800'}`}>
              {isPurchase ? 'Likely Purchase' : 'No Purchase'} ({result.predicted_label})
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Model: <span className="font-medium text-slate-700">{result.model_name}</span>
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onExplain}
          disabled={explainLoading}
          className="inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-navy-800 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {explainLoading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Sparkles className="h-4 w-4 text-teal-300" />
          )}
          {explainLoading ? 'Computing SHAP...' : 'Explain with SHAP'}
        </button>
      </div>

      {/* Probability bar */}
      <div className="mt-6">
        <div className="flex items-end justify-between text-sm">
          <span className="font-medium text-slate-700">Purchase Probability</span>
          <span className="text-xl font-bold text-slate-900">{pct}%</span>
        </div>
        <div className="relative mt-2 h-3.5 w-full overflow-hidden rounded-full bg-slate-100">
          <div
            className={`h-full rounded-full transition-all duration-500 ${isPurchase ? 'bg-gradient-to-r from-blue-600 to-teal-500' : 'bg-slate-400'}`}
            style={{ width: `${Math.min(100, Math.max(0, result.purchase_probability * 100))}%` }}
          />
          <div
            className="absolute inset-y-0 w-0.5 bg-navy-950/70"
            style={{ left: `${result.threshold * 100}%` }}
            title={`Decision threshold: ${result.threshold.toFixed(2)}`}
          />
        </div>
        <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-slate-500">
          <span>0%</span>
          <span className="font-medium text-slate-700">
            Decision threshold: {result.threshold.toFixed(2)} ({thresholdPct}%)
          </span>
          <span>100%</span>
        </div>
      </div>

      {/* Notices for unseen categories / imputed nulls */}
      {(result.unseen_categorical_features?.length > 0 || result.missing_features_imputed?.length > 0) && (
        <div className="mt-5 space-y-2 border-t border-slate-100 pt-4">
          {result.unseen_categorical_features?.length > 0 && (
            <div className="flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <span>
                <strong>Unseen categorical values encoded as all-zeros:</strong>{' '}
                {result.unseen_categorical_features.join(', ')}
              </span>
            </div>
          )}
          {result.missing_features_imputed?.length > 0 && (
            <div className="flex items-start gap-2 rounded-lg bg-blue-50 px-3 py-2 text-xs text-blue-800">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
              <span>
                <strong>Missing values imputed with training statistics:</strong>{' '}
                {result.missing_features_imputed.join(', ')}
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
