import { useEffect, useState, useCallback } from 'react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts'
import { Award, ShieldCheck, Info, Cpu } from 'lucide-react'
import { fetchMetrics, parseApiError } from '../services/api'
import { EmptyState, ErrorBanner, LoadingState } from '../components/StateViews'

const METRIC_SERIES = [
  { key: 'accuracy', label: 'Accuracy', color: '#475569' },
  { key: 'precision', label: 'Precision', color: '#f59e0b' },
  { key: 'recall', label: 'Recall', color: '#0d9488' },
  { key: 'f1_score', label: 'F1-Score', color: '#2563eb' },
  { key: 'roc_auc', label: 'ROC-AUC', color: '#7c3aed' },
]

export default function ModelPerformancePage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadMetrics = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetchMetrics()
      setData(res)
    } catch (err) {
      setError(parseApiError(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadMetrics()
  }, [loadMetrics])

  if (loading) return <LoadingState message="Loading model evaluation metrics..." />
  if (error) return <ErrorBanner error={error} onRetry={loadMetrics} />
  if (!data?.models) {
    return <EmptyState title="No metrics available" description="The backend returned no model evaluation data." />
  }

  const primaryName = data.best_traditional_ml_model?.name
  const bestTestName = data.best_overall_model?.name
  const mlpConfig = data.mlp_threshold_config
  const mlpSummary = data.mlp_training_summary

  const modelRows = Object.entries(data.models)
    .map(([name, info]) => ({
      name,
      family: info.family,
      strategy: info.imbalance_strategy,
      cvF1: info.cv_metrics?.f1_score ?? null,
      cvAuc: info.cv_metrics?.roc_auc ?? null,
      accuracy: info.test_metrics.accuracy,
      precision: info.test_metrics.precision,
      recall: info.test_metrics.recall,
      f1_score: info.test_metrics.f1_score,
      roc_auc: info.test_metrics.roc_auc,
    }))
    .sort((a, b) => b.f1_score - a.f1_score || b.roc_auc - a.roc_auc)

  const chartData = modelRows.map((row) => ({
    model: row.name.replace(' (Baseline)', ' (Base)').replace(' (Class Weighted)', ' (Weighted)'),
    accuracy: row.accuracy,
    precision: row.precision,
    recall: row.recall,
    f1_score: row.f1_score,
    roc_auc: row.roc_auc,
  }))

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-900">Model Performance</h2>
        <p className="mt-1 text-sm text-slate-600">
          Evaluation metrics from{' '}
          <code className="rounded bg-slate-200/70 px-1.5 py-0.5 text-xs">GET /api/metrics</code>{' '}
          measured on the untouched hold-out test set at the baseline 0.50 threshold.
        </p>
      </div>

      {/* Distinction cards */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-teal-200 bg-teal-50/60 p-5 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-teal-800">
            <ShieldCheck className="h-4 w-4 text-teal-600" />
            Deployed Primary Model (CV-Selected)
          </div>
          <p className="mt-2 text-lg font-bold text-slate-900">{primaryName}</p>
          <p className="mt-1 text-xs text-slate-700">
            CV F1: <strong>{data.best_traditional_ml_model?.cv_f1_score?.toFixed(4)}</strong>
            {' · '}Test F1: <strong>{data.best_traditional_ml_model?.test_f1_score?.toFixed(4)}</strong>
            {' · '}Threshold: <strong>0.50</strong>
          </p>
          <p className="mt-2 text-[11px] text-teal-800">
            Selected via 5-fold Stratified CV without peeking at the test set.
          </p>
        </div>

        <div className="rounded-xl border border-blue-200 bg-blue-50/60 p-5 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-blue-800">
            <Award className="h-4 w-4 text-blue-600" />
            Highest Test-Ranked Model (Reporting Only)
          </div>
          <p className="mt-2 text-lg font-bold text-slate-900">{bestTestName}</p>
          <p className="mt-1 text-xs text-slate-700">
            Test F1: <strong>{data.best_overall_model?.test_f1_score?.toFixed(4)}</strong>
            {' · '}Test ROC-AUC: <strong>{data.best_overall_model?.test_roc_auc?.toFixed(4)}</strong>
          </p>
          <p className="mt-2 text-[11px] text-blue-800">
            Reported transparently for analysis — not substituted as the deployed model.
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-600">
            <Cpu className="h-4 w-4 text-slate-600" />
            MLP Neural Network Threshold Config
          </div>
          <p className="mt-2 text-lg font-bold text-slate-900">{mlpConfig?.model_name || 'MLP (Keras)'}</p>
          <p className="mt-1 text-xs text-slate-700">
            Baseline threshold: <strong>{mlpConfig?.baseline_threshold?.toFixed(2) ?? '0.50'}</strong>
            {' · '}Val-selected: <strong>{mlpConfig?.validation_selected_threshold?.toFixed(2) ?? '0.65'}</strong>
          </p>
          <p className="mt-2 text-[11px] text-slate-500">
            Best epoch: {mlpSummary?.best_epoch}/{mlpSummary?.epochs_trained} (Val AUC{' '}
            {mlpSummary?.best_val_auc?.toFixed(4)}). Separate from Random Forest threshold.
          </p>
        </div>
      </div>

      {/* Grouped comparison chart */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">Untouched Test-Set Metric Comparison</h3>
        <p className="mt-1 text-xs text-slate-500">
          Baseline 0.50 probability threshold for every model (including MLP).
        </p>
        <div className="mt-4 h-96 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 12, right: 16, left: 0, bottom: 52 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
              <XAxis
                dataKey="model"
                angle={-22}
                textAnchor="end"
                interval={0}
                height={70}
                tick={{ fontSize: 11, fill: '#334155' }}
              />
              <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: '#475569' }} />
              <Tooltip
                formatter={(value) => Number(value).toFixed(4)}
                contentStyle={{ borderRadius: '0.5rem', borderColor: '#cbd5e1', fontSize: '12px' }}
              />
              <Legend verticalAlign="top" wrapperStyle={{ fontSize: '12px', paddingBottom: '10px' }} />
              {METRIC_SERIES.map((series) => (
                <Bar
                  key={series.key}
                  dataKey={series.key}
                  name={series.label}
                  fill={series.color}
                  radius={[3, 3, 0, 0]}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Full comparison table */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-6 py-4">
          <h3 className="text-base font-semibold text-slate-900">Detailed Metrics Table</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-5 py-3">Model</th>
                <th className="px-4 py-3">Imbalance Strategy</th>
                <th className="px-3 py-3 text-right">CV F1</th>
                <th className="px-3 py-3 text-right">Accuracy</th>
                <th className="px-3 py-3 text-right">Precision</th>
                <th className="px-3 py-3 text-right">Recall</th>
                <th className="px-3 py-3 text-right">F1-Score</th>
                <th className="px-4 py-3 text-right">ROC-AUC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {modelRows.map((row) => {
                const isPrimary = row.name === primaryName
                const isBestTest = row.name === bestTestName
                const isMlp = row.family?.includes('Deep Learning')

                return (
                  <tr
                    key={row.name}
                    className={isPrimary ? 'bg-teal-50/40' : 'hover:bg-slate-50'}
                  >
                    <td className="px-5 py-3.5 font-medium text-slate-900">
                      <div className="flex flex-wrap items-center gap-2">
                        <span>{row.name}</span>
                        {isPrimary && (
                          <span className="rounded-full bg-teal-100 px-2 py-0.5 text-[10px] font-semibold text-teal-800">
                            Deployed (CV)
                          </span>
                        )}
                        {isBestTest && (
                          <span className="rounded-full bg-blue-100 px-2 py-0.5 text-[10px] font-semibold text-blue-800">
                            Top Test Score
                          </span>
                        )}
                        {isMlp && (
                          <span className="rounded-full bg-purple-100 px-2 py-0.5 text-[10px] font-semibold text-purple-800">
                            Deep Learning
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-600">{row.strategy}</td>
                    <td className="px-3 py-3.5 text-right font-mono text-xs text-slate-700">
                      {row.cvF1 !== null ? row.cvF1.toFixed(4) : '—'}
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono text-xs text-slate-700">
                      {row.accuracy.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono text-xs text-slate-700">
                      {row.precision.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono text-xs text-slate-700">
                      {row.recall.toFixed(4)}
                    </td>
                    <td className="px-3 py-3.5 text-right font-mono text-xs font-semibold text-slate-900">
                      {row.f1_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-3.5 text-right font-mono text-xs font-semibold text-slate-900">
                      {row.roc_auc.toFixed(4)}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selection & threshold disclaimer */}
      <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white px-5 py-4 text-xs leading-relaxed text-slate-600 shadow-sm">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <div className="space-y-1">
          <p>{data.selection_note}</p>
          <p>{mlpConfig?.note}</p>
        </div>
      </div>
    </div>
  )
}
