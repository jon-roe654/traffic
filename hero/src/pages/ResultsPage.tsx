import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  RadarChart, PolarGrid, PolarAngleAxis, Radar
} from "recharts"
import { BarChart3, Award } from "lucide-react"
import { API_BASE } from "../App"
const CT = ({ active,payload,label }:any) => {
  if (!active||!payload?.length) return null
  return (
    <div className="glass-card-sm px-4 py-3" style={{ border:"1px solid rgba(255,255,255,0.1)" }}>
      <p className="text-white/35 text-[10px] tracking-widest uppercase mb-2">{label}</p>
      {payload.map((p:any,i:number)=>(
        <p key={i} className="text-white/70 text-xs">{p.name}: <span className="text-white">{p.value}%</span></p>
      ))}
    </div>
  )
}

export default function ResultsPage() {
  const [view,setView] = useState<"Bar Chart"|"Radar"|"Table">("Bar Chart")
  const [models, setModels] = useState<any[]>([])

  useEffect(() => {
    fetch(`${API_BASE}/api/results/benchmarks`)
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d?.models) setModels(d.models) })
      .catch(() => {})
  }, [])

  const barData = models.map(m => ({ name: m.name, mAP: Math.round(m.mAP * 100), F1: Math.round(m.f1 * 100) }))
  const radarData = ["mAP", "precision", "recall", "f1"].map(k => ({
    metric: k === "mAP" ? "mAP" : k.charAt(0).toUpperCase() + k.slice(1),
    AerialFusion: Math.round((models.find(m => m.name === "AerialFusion") || { [k]: 0 })[k] * 100),
    YOLOv8s: Math.round((models.find(m => m.name === "YOLOv8s") || { [k]: 0 })[k] * 100),
    OpenCV: Math.round((models.find(m => m.name === "OpenCV") || { [k]: 0 })[k] * 100),
  }))
  const best = models.length ? models[models.length - 1] : { name: "—", mAP: 0, f1: 0, precision: 0, fps: 0 }
  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Benchmark Suite</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Model Results</h1>
      </motion.div>

      {/* Best performer banner */}
      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.1 }}
        className="glass-card p-5 mb-6 flex flex-wrap gap-5 items-center">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl glass-card-sm flex items-center justify-center">
            <Award size={16} className="text-white/50"/>
          </div>
          <div>
            <p className="section-label">Top Performer</p>
            <p className="text-white text-sm font-light mt-0.5">{best.name}</p>
          </div>
        </div>
        {[{l:"mAP",v:`${(best.mAP*100).toFixed(1)}%`},{l:"F1",v:`${(best.f1*100).toFixed(1)}%`},{l:"Precision",v:`${(best.precision*100).toFixed(1)}%`},{l:"FPS",v:`${best.fps}`}].map(({l,v})=>(
          <div key={l} className="flex flex-col">
            <p className="section-label">{l}</p>
            <p className="text-white/80 text-sm font-light tabular-nums mt-0.5">{v}</p>
          </div>
        ))}
      </motion.div>

      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.2 }} className="glass-card p-6">
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-3">
            <BarChart3 size={14} className="text-white/30"/>
            <p className="text-white/55 text-sm font-light tracking-wider">Performance Comparison</p>
          </div>
          <div className="flex gap-1.5">
            {(["Bar Chart","Radar","Table"] as const).map(v=>(
              <button key={v} onClick={()=>setView(v)}
                className={`px-3 py-1.5 rounded-full text-[11px] tracking-wide uppercase font-light transition-all ${view===v?"pill-active":"pill-idle hover:text-white/50"}`}>{v}</button>
            ))}
          </div>
        </div>

        {view==="Bar Chart" && (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top:5,right:5,bottom:5,left:-15 }} barGap={4}>
                <CartesianGrid strokeDasharray="3 3"/>
                <XAxis dataKey="name" tick={{ fontSize:10 }}/>
                <YAxis domain={[0,100]} tick={{ fontSize:10 }} unit="%"/>
                <Tooltip content={<CT/>}/>
                <Bar dataKey="mAP" fill="rgba(255,255,255,0.55)" radius={[4,4,0,0]} name="mAP"/>
                <Bar dataKey="F1"  fill="rgba(255,255,255,0.22)" radius={[4,4,0,0]} name="F1"/>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
        {view==="Radar" && (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(255,255,255,0.07)"/>
                <PolarAngleAxis dataKey="metric" tick={{ fill:"rgba(255,255,255,0.4)", fontSize:11 }}/>
                <Radar name="AerialFusion" dataKey="AerialFusion" stroke="rgba(255,255,255,0.8)" fill="rgba(255,255,255,0.1)" fillOpacity={0.8}/>
                <Radar name="YOLOv8s"      dataKey="YOLOv8s"      stroke="rgba(255,255,255,0.35)" fill="rgba(255,255,255,0.04)" fillOpacity={0.6}/>
                <Radar name="OpenCV"       dataKey="OpenCV"       stroke="rgba(255,255,255,0.18)" fill="rgba(255,255,255,0.02)" fillOpacity={0.4}/>
              </RadarChart>
            </ResponsiveContainer>
          </div>
        )}
        {view==="Table" && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead><tr className="border-b border-white/[0.06]">
                {["Model","mAP","Precision","Recall","F1","FPS","Size"].map(h=>(
                  <th key={h} className="py-3 px-3 text-left section-label font-normal whitespace-nowrap">{h}</th>
                ))}
              </tr></thead>
              <tbody>
                {models.map((m,i)=>(
                  <motion.tr key={m.name} initial={{ opacity:0, x:-8 }} animate={{ opacity:1, x:0 }} transition={{ delay:i*0.04 }}
                    className={`border-b border-white/[0.04] ${i===models.length-1?"bg-white/[0.025]":""}`}>
                    <td className="py-3 px-3">
                      <div className="flex items-center gap-2">
                        <span className="text-white/75 font-light">{m.name}</span>
                        {i===models.length-1&&<span className="badge text-[9px]">Best</span>}
                      </div>
                    </td>
                    {[m.mAP,m.precision,m.recall,m.f1].map((v,j)=>(
                      <td key={j} className="py-3 px-3">
                        <div className="flex items-center gap-2">
                          <div className="progress-bar-track w-12"><div className="progress-bar-fill" style={{ width:`${v*100}%` }}/></div>
                          <span className="text-white/55 tabular-nums">{(v*100).toFixed(1)}%</span>
                        </div>
                      </td>
                    ))}
                    <td className="py-3 px-3 text-white/45 tabular-nums">{m.fps}</td>
                    <td className="py-3 px-3 text-white/35">{m.size}</td>
                  </motion.tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>
    </div>
  )
}
