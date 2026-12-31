import { useEffect, useState, useCallback } from 'react'
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
} from 'recharts'
import {
  Database,
  ShoppingBag,
  XOctagon,
  Percent,
  CheckCircle2,
  AlertTriangle,
  Cpu,
  Target,
  Activity,
} from 'lucide-react'
import { fetchHealth, fetchMetrics, fetchStats, parseApiError } from '../services/api'
import StatCard from '../components/StatCard'
import { EmptyState, ErrorBanner, LoadingState } from '../components/StateViews'

export default function OverviewPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadData = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [stats, metrics, health] = await Promise.all([
        fetchStats(),
        fetchMetrics(),
        fetchHealth(),
      ])
      setData({ stats, metrics, health })
    } catch (err) {
      setError(parseApiError(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadData()
  }, [loadData])

  if (loading) return <LoadingState message="Loading dataset overview and model status..." />
  if (error) return <ErrorBanner error={error} onRetry={loadData} />
  if (!data?.stats || !data?.metrics) {
    return <EmptyState title="Overview data unavailable" description="Backend returned no dataset summary." />
  }

  const { stats, metrics, health } = data
  const datasetInfo = stats.dataset_info
  const splitInfo = stats.split_info
  const rawDist = stats.class_distribution?.raw
  const dedupDist = stats.class_distribution?.deduplicated
  const trainDist = stats.class_distribution?.train
  const testDist = stats.class_distribution?.test

  const primaryMeta = metrics.best_traditional_ml_model
  const primaryModelName = primaryMeta?.name || health?.primary_model || 'Unavailable'
  const primaryModelTest = metrics.models?.[primaryModelName]?.test_metrics

  const isHealthy = health?.status === 'healthy'

  const classPieData = rawDist
    ? [
        { name: 'No Purchase (False)', value: rawDist.false_count },
        { name: 'Purchase (True)', value: rawDist.true_count },
      ]
    : []

  const splitBarData =
    trainDist && testDist
      ? [
          {
            split: 'Train (80%)',
            'No Purchase': trainDist.false_count,
            Purchase: trainDist.true_count,
          },
          {
            split: 'Test (20%)',
            'No Purchase': testDist.false_count,
            Purchase: testDist.true_count,
          },
        ]
      : []

  return (
    <div className="space-y-6">
      {/* Page header + health pill */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">Overview</h2>
          <p className="mt-1 text-sm text-slate-600">
            Live dataset summary, class balance, and primary model health from the FastAPI backend.
          </p>
        </div>

        <div
          className={`inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-semibold ring-1 ring-inset ${
            isHealthy
              ? 'bg-emerald-50 text-emerald-700 ring-emerald-600/20'
              : 'bg-amber-50 text-amber-800 ring-amber-600/20'
          }`}
        >
          {isHealthy ? (
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
          ) : (
            <AlertTriangle className="h-4 w-4 text-amber-600" />
          )}
          Backend Status: {isHealthy ? 'Healthy' : 'Degraded'}
        </div>
      </div>

      {/* Primary KPI cards — clearly separating raw vs deduplicated */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Original Dataset (Raw)"
          value={datasetInfo.raw_rows.toLocaleString()}
          subtitle={`Purchase: ${rawDist.true_count.toLocaleString()} (${rawDist.true_pct}%) · Non-purchase: ${rawDist.false_count.toLocaleString()} (${rawDist.false_pct}%)`}
          icon={Database}
          accent="blue"
        />
        <StatCard
          label="Deduplicated Dataset (Modeling)"
          value={datasetInfo.rows_after_deduplication.toLocaleString()}
          subtitle={`${datasetInfo.duplicate_rows_found.toLocaleString()} exact duplicate bounce rows removed`}
          icon={ShoppingBag}
          accent="teal"
        />
        <StatCard
          label="Dedup. Class Balance"
          value={`${dedupDist.true_pct}% / ${dedupDist.false_pct}%`}
          subtitle={`${dedupDist.true_count.toLocaleString()} True · ${dedupDist.false_count.toLocaleString()} False`}
          icon={Percent}
          accent="emerald"
        />
        <StatCard
          label="Model Train / Test Split"
          value={`${splitInfo.train_rows.toLocaleString()} / ${splitInfo.test_rows.toLocaleString()}`}
          subtitle={`Stratified ${(1 - splitInfo.test_size) * 100}% / ${splitInfo.test_size * 100}% of ${datasetInfo.rows_after_deduplication.toLocaleString()} · seed ${splitInfo.random_state}`}
          icon={XOctagon}
          accent="amber"
        />
      </div>

      {/* Primary model KPIs */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Primary Deployed Model"
          value={primaryModelName}
          subtitle="Selected via 5-fold CV F1-score"
          icon={Cpu}
          accent="navy"
        />
        <StatCard
          label="Primary Test F1-Score"
          value={primaryModelTest ? primaryModelTest.f1_score.toFixed(4) : '—'}
          subtitle={`CV F1: ${primaryMeta?.cv_f1_score?.toFixed(4) ?? '—'} · threshold ${health?.threshold?.toFixed(2) ?? '0.50'}`}
          icon={Target}
          accent="teal"
        />
        <StatCard
          label="Primary Test ROC-AUC"
          value={primaryModelTest ? primaryModelTest.roc_auc.toFixed(4) : '—'}
          subtitle={`CV ROC-AUC: ${primaryMeta?.cv_roc_auc?.toFixed(4) ?? '—'}`}
          icon={Activity}
          accent="blue"
        />
        <StatCard
          label="Encoded Features & MLP Val"
          value={`${datasetInfo.input_feature_count} → ${datasetInfo.transformed_feature_count}`}
          subtitle={`MLP train/val (from train): ${splitInfo.mlp_train_rows.toLocaleString()} / ${splitInfo.mlp_val_rows.toLocaleString()}`}
          icon={Database}
          accent="navy"
        />
      </div>

      {/* Explicit Raw vs Deduplicated Class Distribution Comparison */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-6 py-4">
          <h3 className="text-base font-semibold text-slate-900">
            Dataset Stage &amp; Class Distribution Summary
          </h3>
          <p className="mt-0.5 text-xs text-slate-500">
            Exact duplicate removal occurred before splitting so identical sessions never appear in both training and test sets.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-5 py-3">Stage</th>
                <th className="px-4 py-3 text-right">Total Sessions</th>
                <th className="px-4 py-3 text-right">No Purchase (False)</th>
                <th className="px-4 py-3 text-right">Purchase (True)</th>
                <th className="px-5 py-3">Purpose</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              <tr>
                <td className="px-5 py-3 font-medium text-slate-900">Original Dataset (Raw)</td>
                <td className="px-4 py-3 text-right font-mono">{rawDist.total.toLocaleString()}</td>
                <td className="px-4 py-3 text-right font-mono">{rawDist.false_count.toLocaleString()} ({rawDist.false_pct}%)</td>
                <td className="px-4 py-3 text-right font-mono text-teal-700">{rawDist.true_count.toLocaleString()} ({rawDist.true_pct}%)</td>
                <td className="px-5 py-3 text-slate-600">Unmodified UCI source file (ID: 468)</td>
              </tr>
              <tr className="bg-teal-50/40">
                <td className="px-5 py-3 font-medium text-slate-900">Deduplicated Dataset</td>
                <td className="px-4 py-3 text-right font-mono font-semibold">{dedupDist.total.toLocaleString()}</td>
                <td className="px-4 py-3 text-right font-mono">{dedupDist.false_count.toLocaleString()} ({dedupDist.false_pct}%)</td>
                <td className="px-4 py-3 text-right font-mono font-semibold text-teal-700">{dedupDist.true_count.toLocaleString()} ({dedupDist.true_pct}%)</td>
                <td className="px-5 py-3 text-slate-600">{datasetInfo.duplicate_rows_found} exact duplicate bounce rows removed</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-slate-900">Training Split (80%)</td>
                <td className="px-4 py-3 text-right font-mono">{trainDist.total.toLocaleString()}</td>
                <td className="px-4 py-3 text-right font-mono">{trainDist.false_count.toLocaleString()} ({trainDist.false_pct}%)</td>
                <td className="px-4 py-3 text-right font-mono text-teal-700">{trainDist.true_count.toLocaleString()} ({trainDist.true_pct}%)</td>
                <td className="px-5 py-3 text-slate-600">5-fold CV, preprocessing fit, SMOTE, MLP split</td>
              </tr>
              <tr>
                <td className="px-5 py-3 font-medium text-slate-900">Hold-Out Test Split (20%)</td>
                <td className="px-4 py-3 text-right font-mono">{testDist.total.toLocaleString()}</td>
                <td className="px-4 py-3 text-right font-mono">{testDist.false_count.toLocaleString()} ({testDist.false_pct}%)</td>
                <td className="px-4 py-3 text-right font-mono text-teal-700">{testDist.true_count.toLocaleString()} ({testDist.true_pct}%)</td>
                <td className="px-5 py-3 text-slate-600">Untouched final evaluation only</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Charts */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900">Target Class Distribution (Raw Dataset)</h3>
          <p className="mt-1 text-xs text-slate-500">
            Strong class imbalance explains why F1-score and ROC-AUC are prioritized over accuracy alone.
          </p>
          <div className="mt-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={classPieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={62}
                  outerRadius={96}
                  paddingAngle={2}
                >
                  <Cell fill="#1e293b" />
                  <Cell fill="#0d9488" />
                </Pie>
                <Tooltip
                  formatter={(value) => [Number(value).toLocaleString(), 'Sessions']}
                  contentStyle={{ borderRadius: '0.5rem', borderColor: '#cbd5e1', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <h3 className="text-base font-semibold text-slate-900">Stratified Train / Test Split</h3>
          <p className="mt-1 text-xs text-slate-500">
            Both splits preserve nearly identical purchase proportions ({trainDist.true_pct}% train vs {testDist.true_pct}% test).
          </p>
          <div className="mt-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitBarData} margin={{ top: 12, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="split" tick={{ fontSize: 12, fill: '#334155' }} />
                <YAxis tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip
                  formatter={(value) => Number(value).toLocaleString()}
                  contentStyle={{ borderRadius: '0.5rem', borderColor: '#cbd5e1', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="No Purchase" fill="#1e293b" radius={[4, 4, 0, 0]} maxBarSize={56} />
                <Bar dataKey="Purchase" fill="#0d9488" radius={[4, 4, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* System details footer strip */}
      <div className="rounded-xl border border-slate-200 bg-white px-5 py-4 text-xs text-slate-600 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span>
            <strong className="text-slate-800">Health Message:</strong> {health?.message}
          </span>
          <span>
            <strong className="text-slate-800">Metrics Source:</strong>{' '}
            {datasetInfo.name} · Generated {new Date(metrics.generated_at).toLocaleString()}
          </span>
        </div>
      </div>
    </div>
  )
}
