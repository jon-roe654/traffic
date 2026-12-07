import { BrowserRouter, Routes, Route } from "react-router-dom"
import Layout from "./components/Layout"
import HeroPage from "./pages/HeroPage"
import DashboardPage from "./pages/DashboardPage"
import DetectPage from "./pages/DetectPage"
import BatchPage from "./pages/BatchPage"
import MapPage from "./pages/MapPage"
import ForecastPage from "./pages/ForecastPage"
import WeatherPage from "./pages/WeatherPage"
import ResultsPage from "./pages/ResultsPage"
import AlgoPage from "./pages/AlgoPage"
import DAAPage from "./pages/DAAPage"

export const API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://localhost:8000"

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/welcome" element={<HeroPage />} />
        <Route element={<Layout />}>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/detect" element={<DetectPage />} />
          <Route path="/batch" element={<BatchPage />} />
          <Route path="/map" element={<MapPage />} />
          <Route path="/forecast" element={<ForecastPage />} />
          <Route path="/weather" element={<WeatherPage />} />
          <Route path="/results" element={<ResultsPage />} />
          <Route path="/algorithms" element={<AlgoPage />} />
          <Route path="/daa" element={<DAAPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
