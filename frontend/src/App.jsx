import { lazy, Suspense } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Layout from './components/Layout'
import { LoadingState } from './components/StateViews'

// Route-based code splitting so each dashboard view loads on demand
const OverviewPage = lazy(() => import('./pages/OverviewPage'))
const PredictionPage = lazy(() => import('./pages/PredictionPage'))
const ModelPerformancePage = lazy(() => import('./pages/ModelPerformancePage'))
const FeatureInsightsPage = lazy(() => import('./pages/FeatureInsightsPage'))

function PageFallback() {
  return <LoadingState message="Loading dashboard view..." />
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route
            index
            element={
              <Suspense fallback={<PageFallback />}>
                <OverviewPage />
              </Suspense>
            }
          />
          <Route
            path="/predict"
            element={
              <Suspense fallback={<PageFallback />}>
                <PredictionPage />
              </Suspense>
            }
          />
          <Route
            path="/performance"
            element={
              <Suspense fallback={<PageFallback />}>
                <ModelPerformancePage />
              </Suspense>
            }
          />
          <Route
            path="/features"
            element={
              <Suspense fallback={<PageFallback />}>
                <FeatureInsightsPage />
              </Suspense>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
