import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts'
import { TrendingUp, TrendingDown, Info } from 'lucide-react'

export default function ShapExplanationCard({ explanation }) {
  const topPositive = explanation.top_positive_contributions || []
  const topNegative = explanation.top_negative_contributions || []

  // Combine top positive and top negative for a clear diverging horizontal bar chart
  const chartData = [
    ...topPositive.map((item) => ({
      feature: item.feature,
      contribution: Number(item.contribution),
      direction: 'Positive',
    })),
    ...[...topNegative].reverse().map((item) => ({
      feature: item.feature,
      contribution: Number(item.contribution),
      direction: 'Negative',
    })),
  ].sort((a, b) => b.contribution - a.contribution)

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
        <div>
          <h3 className="text-lg font-semibold text-slate-900">SHAP Local Explanation</h3>
          <p className="text-xs text-slate-500">
            Positive class: <span className="font-medium text-slate-700">Revenue=True (class {explanation.positive_class})</span>
            {' · '}Base value: <span className="font-medium text-slate-700">{explanation.base_value.toFixed(4)}</span>
            {' · '}Features analyzed: <span className="font-medium text-slate-700">{explanation.feature_contributions?.length ?? 0}</span>
          </p>
        </div>
      </div>

      {/* Diverging horizontal bar chart */}
      <div className="mt-5">
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
          Top Positive &amp; Negative Feature Contributions
        </p>
        {chartData.length > 0 ? (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 8, right: 24, left: 24, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fontSize: 12, fill: '#475569' }}
                  tickFormatter={(v) => v.toFixed(3)}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={130}
                  tick={{ fontSize: 12, fill: '#1e293b' }}
                />
                <Tooltip
                  formatter={(value) => [`${value >= 0 ? '+' : ''}${Number(value).toFixed(5)}`, 'SHAP Contribution']}
                  contentStyle={{ borderRadius: '0.5rem', borderColor: '#cbd5e1', fontSize: '12px' }}
                />
                <ReferenceLine x={0} stroke="#334155" strokeWidth={1.5} />
                <Bar dataKey="contribution" radius={[4, 4, 4, 4]} maxBarSize={28}>
                  {chartData.map((entry) => (
                    <Cell
                      key={entry.feature}
                      fill={entry.contribution >= 0 ? '#0d9488' : '#e11d48'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="py-6 text-center text-sm text-slate-500">No non-zero contributions returned.</p>
        )}
      </div>

      {/* Top 3 positive and negative lists */}
      <div className="mt-6 grid gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-teal-200 bg-teal-50/50 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-teal-800">
            <TrendingUp className="h-4 w-4 text-teal-600" />
            Top 3 Positive Contributions
          </div>
          {topPositive.length > 0 ? (
            <ul className="mt-3 space-y-2">
              {topPositive.map((item) => (
                <li key={item.feature} className="flex items-center justify-between text-sm">
                  <span className="truncate font-medium text-slate-800">{item.feature}</span>
                  <span className="ml-2 font-mono text-xs font-semibold text-teal-700">
                    +{Number(item.contribution).toFixed(5)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-3 text-xs text-slate-500">No positive contributions for this session.</p>
          )}
        </div>

        <div className="rounded-lg border border-rose-200 bg-rose-50/50 p-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-rose-800">
            <TrendingDown className="h-4 w-4 text-rose-600" />
            Top 3 Negative Contributions
          </div>
          {topNegative.length > 0 ? (
            <ul className="mt-3 space-y-2">
              {topNegative.map((item) => (
                <li key={item.feature} className="flex items-center justify-between text-sm">
                  <span className="truncate font-medium text-slate-800">{item.feature}</span>
                  <span className="ml-2 font-mono text-xs font-semibold text-rose-700">
                    {Number(item.contribution).toFixed(5)}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="mt-3 text-xs text-slate-500">No negative contributions for this session.</p>
          )}
        </div>
      </div>

      {/* Required non-causal disclaimer */}
      <div className="mt-5 flex items-start gap-2.5 rounded-lg border border-blue-100 bg-blue-50/60 px-4 py-3 text-xs leading-relaxed text-slate-700">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <p>{explanation.explanation_note}</p>
      </div>
    </div>
  )
}
