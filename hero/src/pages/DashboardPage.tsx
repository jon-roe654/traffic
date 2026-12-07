import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import { Link } from "react-router-dom"
import {
  ScanSearch, Package, Activity, Zap, CheckCircle, XCircle, Clock,
  LayoutDashboard, Map, TrendingUp, CloudSun, BarChart3, FlaskConical, BookOpen,
} from "lucide-react"
import { API_BASE } from "../App"

interface ApiStatus { ok: boolean; latency: number | null }
interface PageInfo {
  id: string; path: string; hash: string; label: string; section: string
  description: string; api: string | null
}

const ICONS: Record<string, typeof ScanSearch> = {
  dashboard: LayoutDashboard, detect: ScanSearch, batch: Package, map: Map,
  forecast: TrendingUp, weather: CloudSun, results: BarChart3,
  algorithms: FlaskConical, daa: BookOpen,
}

const STATS = [
  { icon: ScanSearch, label: "Detection Engines", value: "6", sub: "OpenCV · YOLO · AerialFusion" },
  { icon: Package, label: "Pages Available", value: "9", sub: "Full dashboard navigation" },
  { icon: TrendingUp, label: "Best mAP", value: "83.0%", sub: "AerialFusion @ 0.25 conf" },
  { icon: Zap, label: "Fastest Engine", value: "42 FPS", sub: "YOLOv8n on GPU" },
]

export default function DashboardPage() {
  const [api, setApi] = useState<ApiStatus>({ ok: false, latency: null })
  const [checking, setChecking] = useState(true)
  const [pages, setPages] = useState<PageInfo[]>([])

  useEffect(() => {
    const check = async () => {
      setChecking(true)
      const t0 = Date.now()
      try {
        const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) })
        setApi({ ok: r.ok, latency: Date.now() - t0 })
      } catch {
        setApi({ ok: false, latency: null })
      } finally {
        setChecking(false)
      }
    }
    check()
    const id = setInterval(check, 15000)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    fetch(`${API_BASE}/api/pages`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d?.pages) setPages(d.pages) })
      .catch(() => {})
  }, [])

  const navPages = pages.filter(p => p.id !== "dashboard")

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-6xl mx-auto">
      <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="mb-8">
        <p className="section-label mb-1">Overview</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">
          Mission Control
        </h1>
        <p className="text-white/35 text-sm font-light mt-2">
          Aerial Traffic Intelligence System with Explainable AI
        </p>
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.05 }}
        className={`glass-card p-4 mb-6 flex items-center gap-3 ${api.ok ? "border-green-500/20" : "border-red-500/15"}`}>
        {checking ? (
          <div className="w-2 h-2 rounded-full bg-white/30 pulse-dot" />
        ) : api.ok ? (
          <CheckCircle size={14} className="text-green-400/70 shrink-0" />
        ) : (
          <XCircle size={14} className="text-red-400/60 shrink-0" />
        )}
        <div className="flex-1 min-w-0">
          <p className="text-white/70 text-xs font-light">
            {checking ? "Checking backend…" : api.ok
              ? `Backend online · ${api.latency}ms · ${API_BASE}`
              : `Backend offline · Start with: python api.py`}
          </p>
        </div>
        {api.ok && <span className="badge shrink-0">Live</span>}
        {!api.ok && !checking && (
          <span className="badge shrink-0" style={{ borderColor: "rgba(239,68,68,0.3)", color: "rgba(239,68,68,0.6)" }}>Offline</span>
        )}
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
        className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        {STATS.map((s, i) => {
          const Icon = s.icon
          return (
            <motion.div key={s.label} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 + i * 0.05 }}
              className="glass-card p-5">
              <div className="flex items-center gap-2 mb-3">
                <div className="w-7 h-7 glass-card-sm rounded-xl flex items-center justify-center">
                  <Icon size={13} className="text-white/45" />
                </div>
                <p className="section-label">{s.label}</p>
              </div>
              <p className="text-white text-2xl font-light tabular-nums mb-1">{s.value}</p>
              <p className="text-white/25 text-[10px] font-light">{s.sub}</p>
            </motion.div>
          )
        })}
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.25 }}
        className="glass-card p-6 mb-8">
        <p className="section-label mb-4">AerialFusion Detection Pipeline</p>
        <div className="flex flex-wrap gap-2 items-center">
          {["Image Input", "MSER Blob", "Sobel+Canny", "HSV Saturation", "Top-Hat Morph", "YOLO (altitude)", "NMS Fusion", "SAHI Refinement", "Annotated Output"].map((s, i, arr) => (
            <div key={s} className="flex items-center gap-2">
              <span className="badge">{s}</span>
              {i < arr.length - 1 && <span className="text-white/15 text-xs">→</span>}
            </div>
          ))}
        </div>
        <div className="mt-4 flex flex-wrap gap-6">
          {[
            { icon: Activity, label: "6 detection passes per image" },
            { icon: Clock, label: "~120ms per image (GPU)" },
            { icon: Zap, label: "SAHI recovers +15% small vehicles" },
          ].map(({ icon: Icon, label }) => (
            <div key={label} className="flex items-center gap-2">
              <Icon size={11} className="text-white/25" />
              <span className="text-white/35 text-xs font-light">{label}</span>
            </div>
          ))}
        </div>
      </motion.div>

      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }}>
        <p className="section-label mb-4">All Pages · {navPages.length || 8} features</p>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {(navPages.length ? navPages : [
            { id: "detect", path: "/detect", label: "Detect", section: "Detection", description: "Single image detection", api: "POST /api/detect" },
            { id: "batch", path: "/batch", label: "Batch", section: "Detection", description: "Multi-image batch", api: "POST /api/batch" },
          ] as PageInfo[]).map((p, i) => {
            const Icon = ICONS[p.id] || ScanSearch
            return (
              <motion.div key={p.id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 + i * 0.04 }}>
                <Link to={p.path} className="glass-card glass-card-hover p-5 flex flex-col gap-3 no-underline group block h-full">
                  <div className="flex items-center gap-3">
                    <div className="w-8 h-8 glass-card-sm rounded-xl flex items-center justify-center">
                      <Icon size={14} className="text-white/45" />
                    </div>
                    <div>
                      <p className="text-white/80 text-sm font-light">{p.label}</p>
                      <p className="section-label mt-0.5">{p.section}</p>
                    </div>
                  </div>
                  <p className="text-white/35 text-xs font-light leading-relaxed flex-1">{p.description}</p>
                  {p.api && <span className="badge w-fit">{p.api}</span>}
                  <span className="text-white/40 text-xs tracking-wide group-hover:text-white/65 transition-colors">Open →</span>
                </Link>
              </motion.div>
            )
          })}
        </div>
      </motion.div>
    </div>
  )
}
