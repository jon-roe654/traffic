import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import { CloudSun, CloudRain, Wind, CloudSnow, Eye, Thermometer, Droplets, Gauge } from "lucide-react"
import { API_BASE } from "../App"

const ICON_MAP: Record<string, typeof CloudSun> = {
  clear: CloudSun, rain: CloudRain, fog: Wind, snow: CloudSnow, overcast: Eye, heat: Thermometer,
}

const SUMMARY_ICONS: Record<string, typeof Gauge> = {
  "Best Accuracy": Gauge, "Worst Condition": Eye, "Avg Degradation": Droplets,
}

export default function WeatherPage() {
  const [conditions, setConditions] = useState<any[]>([])
  const [summary, setSummary] = useState<any[]>([])

  useEffect(() => {
    fetch(`${API_BASE}/api/weather/impact`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.conditions) setConditions(d.conditions)
        if (d?.summary) setSummary(d.summary)
      })
      .catch(() => {})
  }, [])

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="mb-8">
        <p className="section-label mb-1">Environmental Factors</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Weather Impact</h1>
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
        className="glass-card p-5 mb-6 flex flex-wrap gap-6 items-center">
        {summary.map(({ label, value, sub }) => {
          const Icon = SUMMARY_ICONS[label] || Gauge
          return (
            <div key={label} className="flex items-start gap-3">
              <Icon size={14} className="text-white/25 mt-0.5 shrink-0" />
              <div>
                <p className="section-label">{label}</p>
                <p className="text-white text-sm font-light mt-0.5">{value}</p>
                <p className="text-white/25 text-[10px]">{sub}</p>
              </div>
            </div>
          )
        })}
      </motion.div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {conditions.map((c, i) => {
          const Icon = ICON_MAP[c.icon] || CloudSun
          const good = c.impact === 0
          const pct = Math.abs(c.impact)
          const barC = good ? "rgba(160,255,200,0.6)" : `rgba(255,${Math.max(80, 200 - pct * 3)},${Math.max(60, 180 - pct * 2)},0.55)`
          return (
            <motion.div key={c.label} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.12 + i * 0.06 }}
              className="glass-card glass-card-hover p-5 flex flex-col gap-4">
              <div className="flex items-start justify-between">
                <div className="flex items-center gap-3">
                  <div className="w-9 h-9 rounded-xl glass-card-sm flex items-center justify-center">
                    <Icon size={17} className="text-white/55" />
                  </div>
                  <div>
                    <p className="text-white/80 text-sm font-light">{c.label}</p>
                    <p className="text-white/30 text-[10px] tracking-wider mt-0.5">{c.temp} · {c.vis} vis.</p>
                  </div>
                </div>
                <span className={`text-lg font-light tabular-nums ${good ? "text-green-400/70" : "text-white/50"}`}>
                  {good ? "+0" : c.impact}%
                </span>
              </div>
              <div>
                <div className="flex justify-between mb-1.5">
                  <span className="text-white/25 text-[10px] uppercase tracking-wide">Accuracy impact</span>
                  <span className="text-white/30 text-[10px]">{good ? "Baseline" : `−${pct}%`}</span>
                </div>
                <div className="progress-bar-track">
                  <motion.div className="h-full rounded-full" style={{ background: barC }}
                    initial={{ width: 0 }} animate={{ width: good ? "100%" : `${100 - pct}%` }}
                    transition={{ duration: 0.8, delay: 0.2 + i * 0.06 }} />
                </div>
              </div>
              <p className="text-white/35 text-[11px] leading-relaxed font-light">{c.desc}</p>
            </motion.div>
          )
        })}
      </div>
    </div>
  )
}
