export default function StatCard({ label, value, subtitle, icon: Icon, accent = 'blue' }) {
  const accentStyles = {
    blue: 'bg-blue-50 text-blue-600 ring-blue-500/15',
    teal: 'bg-teal-50 text-teal-600 ring-teal-500/15',
    navy: 'bg-slate-100 text-slate-700 ring-slate-500/15',
    emerald: 'bg-emerald-50 text-emerald-600 ring-emerald-500/15',
    amber: 'bg-amber-50 text-amber-600 ring-amber-500/15',
    rose: 'bg-rose-50 text-rose-600 ring-rose-500/15',
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm transition-shadow hover:shadow-md">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{label}</p>
          <p className="mt-2 break-words text-xl font-bold leading-snug tracking-tight text-slate-900 xl:text-[22px]">
            {value}
          </p>
          {subtitle && <p className="mt-1 text-xs text-slate-500">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ring-1 ring-inset ${accentStyles[accent] || accentStyles.blue}`}>
            <Icon className="h-5 w-5" />
          </div>
        )}
      </div>
    </div>
  )
}
