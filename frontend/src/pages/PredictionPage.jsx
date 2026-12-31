import { useState } from 'react'
import { Loader2, RotateCcw, Send, Database } from 'lucide-react'
import {
  EMPTY_FORM_VALUES,
  FORM_GROUPS,
  VERIFIED_DATASET_SAMPLES,
  validateAndBuildPayload,
} from '../constants/sessionSchema'
import { explainPrediction, parseApiError, predictPurchase } from '../services/api'
import PredictionResultCard from '../components/PredictionResultCard'
import ShapExplanationCard from '../components/ShapExplanationCard'
import { ErrorBanner } from '../components/StateViews'

export default function PredictionPage() {
  const [values, setValues] = useState(EMPTY_FORM_VALUES)
  const [fieldErrors, setFieldErrors] = useState({})
  const [lastPayload, setLastPayload] = useState(null)
  const [activeSampleNote, setActiveSampleNote] = useState(null)

  const [predicting, setPredicting] = useState(false)
  const [predictError, setPredictError] = useState(null)
  const [prediction, setPrediction] = useState(null)

  const [explaining, setExplaining] = useState(false)
  const [explainError, setExplainError] = useState(null)
  const [explanation, setExplanation] = useState(null)

  const handleChange = (name, value) => {
    setValues((prev) => ({ ...prev, [name]: value }))
    if (fieldErrors[name]) {
      setFieldErrors((prev) => {
        const next = { ...prev }
        delete next[name]
        return next
      })
    }
    setActiveSampleNote(null)
  }

  const loadVerifiedSample = (key) => {
    const sample = VERIFIED_DATASET_SAMPLES[key]
    if (!sample) return
    setValues({ ...sample.values })
    setFieldErrors({})
    setPredictError(null)
    setExplainError(null)
    setPrediction(null)
    setExplanation(null)
    setActiveSampleNote(`Loaded verified ${sample.label} (${sample.actualOutcome}).`)
  }

  const handleReset = () => {
    setValues(EMPTY_FORM_VALUES)
    setFieldErrors({})
    setLastPayload(null)
    setPrediction(null)
    setExplanation(null)
    setPredictError(null)
    setExplainError(null)
    setActiveSampleNote(null)
  }

  const handlePredict = async (e) => {
    e.preventDefault()
    setPredictError(null)
    setExplainError(null)
    setExplanation(null)

    const { errors, payload } = validateAndBuildPayload(values)
    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors)
      setPrediction(null)
      return
    }

    setFieldErrors({})
    setPredicting(true)
    try {
      const result = await predictPurchase(payload)
      setPrediction(result)
      setLastPayload(payload)
    } catch (err) {
      setPrediction(null)
      setPredictError(parseApiError(err))
    } finally {
      setPredicting(false)
    }
  }

  const handleExplain = async () => {
    // Use the exact validated payload that produced the current prediction
    let payloadToExplain = lastPayload
    if (!payloadToExplain) {
      const { errors, payload } = validateAndBuildPayload(values)
      if (Object.keys(errors).length > 0) {
        setFieldErrors(errors)
        return
      }
      payloadToExplain = payload
    }

    setExplaining(true)
    setExplainError(null)
    try {
      const result = await explainPrediction(payloadToExplain)
      setExplanation(result)
    } catch (err) {
      // Keep prediction result intact if SHAP endpoint fails
      setExplanation(null)
      setExplainError(parseApiError(err, 'Could not retrieve SHAP explanation.'))
    } finally {
      setExplaining(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">Purchase Prediction</h2>
          <p className="mt-1 text-sm text-slate-600">
            Submit all 17 shopping-session features to run prediction via{' '}
            <code className="rounded bg-slate-200/70 px-1.5 py-0.5 text-xs">POST /api/predict</code>{' '}
            and optionally explain with{' '}
            <code className="rounded bg-slate-200/70 px-1.5 py-0.5 text-xs">POST /api/explain</code>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => loadVerifiedSample('purchase')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-medium text-teal-800 transition-colors hover:bg-teal-100"
          >
            <Database className="h-3.5 w-3.5" />
            Load Verified Purchase (Row #5464)
          </button>
          <button
            type="button"
            onClick={() => loadVerifiedSample('nonPurchase')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100"
          >
            <Database className="h-3.5 w-3.5" />
            Load Verified Non-Purchase (Row #0)
          </button>
        </div>
      </div>

      {activeSampleNote && (
        <div className="rounded-lg border border-blue-200 bg-blue-50 px-4 py-2.5 text-xs font-medium text-blue-800">
          {activeSampleNote} These values come directly from <code>dataset/online_shoppers_intention.csv</code>.
        </div>
      )}

      {/* Prediction & SHAP Results */}
      {predictError && <ErrorBanner error={predictError} />}
      {prediction && (
        <PredictionResultCard
          result={prediction}
          onExplain={handleExplain}
          explainLoading={explaining}
        />
      )}
      {explainError && (
        <div className="space-y-1">
          <p className="text-xs font-medium text-slate-500">
            SHAP explanation request failed (your prediction result above remains valid):
          </p>
          <ErrorBanner error={explainError} onRetry={handleExplain} />
        </div>
      )}
      {explanation && <ShapExplanationCard explanation={explanation} />}

      {/* Input form */}
      <form onSubmit={handlePredict} noValidate className="space-y-6">
        {FORM_GROUPS.map((group) => (
          <section key={group.title} className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="border-b border-slate-100 pb-3">
              <h3 className="text-base font-semibold text-slate-900">{group.title}</h3>
              <p className="mt-0.5 text-xs text-slate-500">{group.description}</p>
            </div>

            <div className="mt-5 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
              {group.fields.map((field) => {
                const errMsg = fieldErrors[field.name]
                const inputClasses = [
                  'mt-1.5 block w-full rounded-lg border bg-white px-3 py-2 text-sm text-slate-900 shadow-sm transition-colors focus:outline-none focus:ring-2',
                  errMsg
                    ? 'border-rose-400 focus:border-rose-500 focus:ring-rose-200'
                    : 'border-slate-300 focus:border-blue-500 focus:ring-blue-200',
                ].join(' ')

                return (
                  <div key={field.name}>
                    <label
                      htmlFor={`field-${field.name}`}
                      className="block text-sm font-medium text-slate-800"
                    >
                      {field.label}
                      <span className="ml-1 text-rose-500">*</span>
                    </label>

                    {field.type === 'select' || field.type === 'boolean' ? (
                      <select
                        id={`field-${field.name}`}
                        name={field.name}
                        value={values[field.name]}
                        onChange={(e) => handleChange(field.name, e.target.value)}
                        className={inputClasses}
                      >
                        <option value="">Select {field.label.toLowerCase()}...</option>
                        {field.options.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={`field-${field.name}`}
                        name={field.name}
                        type="number"
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        placeholder={field.placeholder}
                        value={values[field.name]}
                        onChange={(e) => handleChange(field.name, e.target.value)}
                        className={inputClasses}
                      />
                    )}

                    {errMsg ? (
                      <p className="mt-1 text-xs font-medium text-rose-600">{errMsg}</p>
                    ) : (
                      <p className="mt-1 text-xs text-slate-500">{field.help}</p>
                    )}
                  </div>
                )
              })}
            </div>
          </section>
        ))}

        {/* Form actions */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-6 py-4 shadow-sm">
          <p className="text-xs text-slate-500">
            All 17 fields are required. Predictions are based strictly on submitted session features.
          </p>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition-colors hover:bg-slate-100"
            >
              <RotateCcw className="h-4 w-4" />
              Clear Form
            </button>
            <button
              type="submit"
              disabled={predicting}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {predicting ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
              {predicting ? 'Predicting...' : 'Predict Purchase Intention'}
            </button>
          </div>
        </div>
      </form>
    </div>
  )
}
