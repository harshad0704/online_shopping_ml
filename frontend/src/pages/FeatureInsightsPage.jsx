import { useEffect, useState, useCallback } from 'react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from 'recharts'
import { Info } from 'lucide-react'
import { fetchStats, parseApiError } from '../services/api'
import { FEATURE_INTERPRETATIONS } from '../constants/sessionSchema'
import { EmptyState, ErrorBanner, LoadingState } from '../components/StateViews'

const BAR_COLORS = ['#0d9488', '#0f766e', '#2563eb', '#1d4ed8', '#3b82f6']

export default function FeatureInsightsPage() {
  const [stats, setStats] = useState(null)
  const [selectedModel, setSelectedModel] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadStats = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetchStats()
      setStats(res)
      const modelKeys = Object.keys(res.feature_importance_top15 || {})
      if (modelKeys.length > 0) {
        setSelectedModel((prev) => (prev && modelKeys.includes(prev) ? prev : modelKeys[0]))
      }
    } catch (err) {
      setError(parseApiError(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadStats()
  }, [loadStats])

  if (loading) return <LoadingState message="Loading feature importance insights..." />
  if (error) return <ErrorBanner error={error} onRetry={loadStats} />

  const importanceMap = stats?.feature_importance_top15 || {}
  const modelKeys = Object.keys(importanceMap)

  if (modelKeys.length === 0) {
    return (
      <EmptyState
        title="No feature importance data found"
        description="The backend response did not contain tree-based feature importance rankings."
      />
    )
  }

  const features = importanceMap[selectedModel] || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">Feature Insights</h2>
          <p className="mt-1 text-sm text-slate-600">
            Top 15 transformed feature importances returned by{' '}
            <code className="rounded bg-slate-200/70 px-1.5 py-0.5 text-xs">GET /api/stats</code>.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm">
          {modelKeys.map((modelKey) => (
            <button
              key={modelKey}
              type="button"
              onClick={() => setSelectedModel(modelKey)}
              className={[
                'rounded-md px-3 py-1.5 text-xs font-semibold transition-colors',
                selectedModel === modelKey
                  ? 'bg-navy-900 text-white shadow-sm'
                  : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900',
              ].join(' ')}
            >
              {modelKey}
            </button>
          ))}
        </div>
      </div>

      {/* Horizontal bar chart */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h3 className="text-base font-semibold text-slate-900">
          Top 15 Feature Importances — {selectedModel}
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Global tree-based importance scores across all {stats.dataset_info?.transformed_feature_count} transformed features.
        </p>

        <div className="mt-4 h-[460px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={features}
              layout="vertical"
              margin={{ top: 8, right: 32, left: 24, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
              <XAxis
                type="number"
                tick={{ fontSize: 12, fill: '#475569' }}
                tickFormatter={(v) => v.toFixed(2)}
              />
              <YAxis
                type="category"
                dataKey="feature"
                width={175}
                tick={{ fontSize: 12, fill: '#1e293b' }}
              />
              <Tooltip
                formatter={(value) => [Number(value).toFixed(4), 'Importance']}
                contentStyle={{ borderRadius: '0.5rem', borderColor: '#cbd5e1', fontSize: '12px' }}
              />
              <Bar dataKey="importance" radius={[0, 4, 4, 0]} maxBarSize={22}>
                {features.map((entry, idx) => (
                  <Cell key={entry.feature} fill={BAR_COLORS[Math.min(idx, BAR_COLORS.length - 1)]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Non-causal interpretation table */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-6 py-4">
          <h3 className="text-base font-semibold text-slate-900">Feature Interpretation Guide</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-5 py-3">Rank</th>
                <th className="px-4 py-3">Feature</th>
                <th className="px-4 py-3 text-right">Importance</th>
                <th className="px-5 py-3">Interpretation (Association Only)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {features.map((item, idx) => (
                <tr key={item.feature} className="hover:bg-slate-50">
                  <td className="px-5 py-3 font-mono text-xs text-slate-500">#{idx + 1}</td>
                  <td className="px-4 py-3 font-medium text-slate-900">{item.feature}</td>
                  <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-teal-700">
                    {Number(item.importance).toFixed(4)}
                  </td>
                  <td className="px-5 py-3 text-xs text-slate-600">
                    {FEATURE_INTERPRETATIONS[item.feature] ||
                      'Transformed categorical or numeric session indicator used by the tree ensemble.'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Non-causal disclaimer */}
      <div className="flex items-start gap-2.5 rounded-xl border border-blue-100 bg-blue-50/70 px-5 py-4 text-xs leading-relaxed text-slate-700">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <p>
          <strong>Important note:</strong> Tree-based feature importance measures how strongly each
          feature contributes to reducing prediction error inside the model. It indicates statistical
          association in the training dataset — it does <strong>not</strong> prove real-world causation.
        </p>
      </div>
    </div>
  )
}
