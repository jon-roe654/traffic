import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, LineChart, Line, Legend
} from "recharts"
import { TrendingUp, Activity } from "lucide-react"
import { API_BASE } from "../App"
const CT = ({ active, payload, label }: any) => {
  if (!active||!payload?.length) return null
  return (
    <div className="glass-card-sm px-4 py-3" style={{ border:"1px solid rgba(255,255,255,0.1)" }}>
      <p className="text-white/35 text-[10px] tracking-widest uppercase mb-2">{label}</p>
      {payload.map((p:any,i:number)=>(
        <p key={i} className="text-white/70 text-xs">{p.name}: <span className="text-white font-light">{p.value}</span></p>
      ))}
    </div>
  )
}

export default function ForecastPage() {
  const [view,setView] = useState<"Hourly"|"Weekly">("Hourly")
  const [dayData, setDayData] = useState<any[]>([])
  const [weekData, setWeekData] = useState<any[]>([])
  const [metrics, setMetrics] = useState<any[]>([])

  useEffect(() => {
    fetch(`${API_BASE}/api/forecast?view=both`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.hourly) setDayData(d.hourly)
        if (d?.weekly) setWeekData(d.weekly)
        if (d?.metrics) setMetrics(d.metrics)
      })
      .catch(() => {})
  }, [])
  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Temporal Analysis</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Traffic Forecast</h1>
      </motion.div>

      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.1 }}
        className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
        {metrics.map((m,i)=>(
          <motion.div key={m.label} initial={{ opacity:0, y:10 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.1+i*0.05 }}
            className="glass-card p-5">
            <div className="flex items-center gap-2 mb-2">
              <Activity size={11} className="text-white/25"/>
              <p className="section-label">{m.label}</p>
            </div>
            <p className="text-white text-2xl font-light tabular-nums">
              {m.value}<span className="text-white/30 text-sm ml-1">{m.unit}</span>
            </p>
            <p className="text-white/25 text-[10px] mt-1">{m.note}</p>
          </motion.div>
        ))}
      </motion.div>

      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.2 }} className="glass-card p-6">
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-3">
            <TrendingUp size={15} className="text-white/35"/>
            <p className="text-white/60 text-sm font-light tracking-wider">
              {view==="Hourly"?"24-Hour Profile":"7-Day Forecast"}
            </p>
          </div>
          <div className="flex gap-1.5">
            {(["Hourly","Weekly"] as const).map(v=>(
              <button key={v} onClick={()=>setView(v)}
                className={`px-4 py-1.5 rounded-full text-[11px] tracking-wide uppercase font-light transition-all ${view===v?"pill-active":"pill-idle hover:text-white/50"}`}>{v}</button>
            ))}
          </div>
        </div>
        <div className="h-72 sm:h-80">
          <ResponsiveContainer width="100%" height="100%">
            {view==="Hourly" ? (
              <AreaChart data={dayData} margin={{ top:5,right:5,bottom:5,left:-10 }}>
                <defs>
                  <linearGradient id="gA" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="rgba(255,255,255,0.18)"/>
                    <stop offset="95%" stopColor="rgba(255,255,255,0)"/>
                  </linearGradient>
                  <linearGradient id="gP" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="rgba(255,255,255,0.06)"/>
                    <stop offset="95%" stopColor="rgba(255,255,255,0)"/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3"/>
                <XAxis dataKey="hour" tick={{ fontSize:10 }} interval={3}/>
                <YAxis tick={{ fontSize:10 }}/>
                <Tooltip content={<CT/>}/>
                <Legend wrapperStyle={{ fontSize:11, color:"rgba(255,255,255,0.35)", letterSpacing:"0.1em" }}/>
                <Area type="monotone" dataKey="upper" stroke="none" fill="rgba(255,255,255,0.04)" name="Band"/>
                <Area type="monotone" dataKey="predicted" stroke="rgba(255,255,255,0.35)" strokeWidth={1.5} fill="url(#gP)" name="Predicted" strokeDasharray="4 3"/>
                <Area type="monotone" dataKey="actual" stroke="rgba(255,255,255,0.7)" strokeWidth={2} fill="url(#gA)" name="Actual"/>
              </AreaChart>
            ) : (
              <LineChart data={weekData} margin={{ top:5,right:5,bottom:5,left:-10 }}>
                <CartesianGrid strokeDasharray="3 3"/>
                <XAxis dataKey="day" tick={{ fontSize:11 }}/>
                <YAxis tick={{ fontSize:10 }}/>
                <Tooltip content={<CT/>}/>
                <Legend wrapperStyle={{ fontSize:11, color:"rgba(255,255,255,0.35)", letterSpacing:"0.1em" }}/>
                <Line type="monotone" dataKey="vehicles" stroke="rgba(255,255,255,0.7)" strokeWidth={2} dot={{ fill:"rgba(255,255,255,0.6)",r:3 }} name="Actual"/>
                <Line type="monotone" dataKey="forecast" stroke="rgba(255,255,255,0.32)" strokeWidth={1.5} strokeDasharray="4 3" dot={false} name="Forecast"/>
              </LineChart>
            )}
          </ResponsiveContainer>
        </div>
      </motion.div>
    </div>
  )
}
