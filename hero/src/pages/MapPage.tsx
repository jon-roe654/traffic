import { useState, useEffect } from "react"
import { motion } from "framer-motion"
import { Map, ZoomIn, ZoomOut, Layers } from "lucide-react"
import { API_BASE } from "../App"

interface Cluster { id:number; x:number; y:number; count:number; label:string; density:string }
const DENSITY_COLOR: Record<string,string> = {
  High:   "rgba(255,100,100,0.8)",
  Medium: "rgba(255,200,80,0.75)",
  Low:    "rgba(100,220,180,0.75)",
}

export default function MapPage() {
  const [clusters, setClusters] = useState<Cluster[]>([])
  const [layers, setLayers] = useState<string[]>(["Satellite", "Road", "Heatmap", "Night"])
  const [zoom, setZoom]     = useState(1)
  const [layer, setLayer]   = useState("Satellite")
  const [selected, setSelected] = useState<Cluster|null>(null)

  useEffect(() => {
    fetch(`${API_BASE}/api/map/clusters`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.clusters) setClusters(d.clusters)
        if (d?.layers) setLayers(d.layers)
      })
      .catch(() => {})
  }, [])

  if (!clusters.length) {
    return (
      <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
        <p className="text-white/30 text-sm font-light">Loading map data…</p>
      </div>
    )
  }

  const maxCount = Math.max(...clusters.map(c=>c.count))

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Spatial Intelligence</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Map View</h1>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Map */}
        <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.1 }}
          className="glass-card overflow-hidden lg:col-span-2">
          {/* Controls */}
          <div className="p-4 border-b border-white/[0.05] flex items-center gap-3 flex-wrap">
            <Layers size={13} className="text-white/30" />
            <div className="flex gap-1.5 flex-wrap flex-1">
              {layers.map(l=>(
                <button key={l} onClick={()=>setLayer(l)}
                  className={`px-3 py-1.5 rounded-xl text-[10px] tracking-wide uppercase font-light transition-all ${layer===l?"pill-active":"pill-idle hover:text-white/50"}`}>{l}</button>
              ))}
            </div>
            <div className="flex gap-1.5">
              <button onClick={()=>setZoom(z=>Math.min(2,z+0.15))} className="w-7 h-7 glass-card-sm rounded-xl flex items-center justify-center text-white/40 hover:text-white/70"><ZoomIn size={12}/></button>
              <button onClick={()=>setZoom(z=>Math.max(0.6,z-0.15))} className="w-7 h-7 glass-card-sm rounded-xl flex items-center justify-center text-white/40 hover:text-white/70"><ZoomOut size={12}/></button>
            </div>
          </div>

          {/* SVG map */}
          <div className="relative overflow-hidden" style={{ height:380 }}>
            <svg viewBox="0 0 100 80" className="w-full h-full" style={{ transform:`scale(${zoom})`, transition:"transform 0.3s", transformOrigin:"center" }}>
              {/* Background */}
              <rect width="100" height="80" fill={layer==="Night"?"rgba(2,4,12,1)":layer==="Road"?"rgba(10,12,18,1)":"rgba(8,14,22,1)"} />

              {/* Grid */}
              {[...Array(10)].map((_,i)=>(
                <g key={i}>
                  <line x1={i*10} y1={0} x2={i*10} y2={80} stroke="rgba(255,255,255,0.03)" strokeWidth="0.3"/>
                  <line x1={0} y1={i*8} x2={100} y2={i*8} stroke="rgba(255,255,255,0.03)" strokeWidth="0.3"/>
                </g>
              ))}

              {/* Roads */}
              {[[[5,40],[95,40]],[[50,5],[50,75]],[[10,10],[90,70]],[[90,10],[10,70]]].map((pts,i)=>(
                <polyline key={i} points={pts.map(p=>p.join(",")).join(" ")} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="1"/>
              ))}

              {/* Heatmap blobs (when Heatmap layer) */}
              {layer==="Heatmap" && clusters.map(c=>(
                <circle key={c.id} cx={c.x} cy={c.y} r={c.count/maxCount*14+4}
                  fill={`rgba(255,${Math.max(40,160-c.count*2)},40,${c.count/maxCount*0.35+0.05})`} />
              ))}

              {/* Vehicle clusters */}
              {clusters.map(c=>(
                <g key={c.id} onClick={()=>setSelected(c)} style={{ cursor:"pointer" }}>
                  <motion.circle cx={c.x} cy={c.y} r={c.count/maxCount*8+3}
                    fill={DENSITY_COLOR[c.density]} fillOpacity={0.25}
                    animate={{ r:[c.count/maxCount*8+3, c.count/maxCount*8+5, c.count/maxCount*8+3] }}
                    transition={{ duration:2+c.id*0.3, repeat:Infinity, ease:"easeInOut" }} />
                  <circle cx={c.x} cy={c.y} r={3} fill={DENSITY_COLOR[c.density]} />
                  <text x={c.x} y={c.y-5} textAnchor="middle" fontSize="2.2" fill="rgba(255,255,255,0.6)">{c.count}</text>
                </g>
              ))}
            </svg>

            {/* Layer watermark */}
            <div className="absolute bottom-3 right-3">
              <span className="badge">{layer} view · zoom {zoom.toFixed(1)}×</span>
            </div>
          </div>
        </motion.div>

        {/* Sidebar panel */}
        <div className="flex flex-col gap-4">
          {/* Legend */}
          <motion.div initial={{ opacity:0, x:10 }} animate={{ opacity:1, x:0 }} transition={{ delay:0.15 }} className="glass-card p-5">
            <p className="section-label mb-3">Density Legend</p>
            {Object.entries(DENSITY_COLOR).map(([d,c])=>(
              <div key={d} className="flex items-center gap-3 mb-2">
                <div className="w-2.5 h-2.5 rounded-full shrink-0" style={{ background:c }} />
                <span className="text-white/50 text-xs font-light flex-1">{d} density</span>
              </div>
            ))}
          </motion.div>

          {/* Selected zone */}
          {selected ? (
            <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} className="glass-card p-5">
              <p className="section-label mb-3">Selected Zone</p>
              <p className="text-white/75 text-sm font-light mb-3">{selected.label}</p>
              <div className="flex flex-col gap-2">
                <div className="flex justify-between">
                  <span className="text-white/30 text-xs">Vehicles</span>
                  <span className="text-white/65 text-xs tabular-nums">{selected.count}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-white/30 text-xs">Density</span>
                  <span className="text-xs" style={{ color:DENSITY_COLOR[selected.density] }}>{selected.density}</span>
                </div>
                <div className="progress-bar-track mt-2">
                  <div className="progress-bar-fill" style={{ width:`${(selected.count/maxCount)*100}%`, background:DENSITY_COLOR[selected.density] }} />
                </div>
              </div>
            </motion.div>
          ) : (
            <div className="glass-card p-5 flex items-center justify-center min-h-[120px]">
              <p className="text-white/20 text-xs text-center font-light">Click a cluster on the map to inspect</p>
            </div>
          )}

          {/* Zone summary */}
          <motion.div initial={{ opacity:0, x:10 }} animate={{ opacity:1, x:0 }} transition={{ delay:0.2 }} className="glass-card p-5">
            <p className="section-label mb-3">Zone Summary</p>
            {clusters.map(c=>(
              <button key={c.id} onClick={()=>setSelected(c)}
                className={`w-full flex items-center gap-3 py-1.5 text-left hover:bg-white/[0.02] rounded-lg px-1 transition-colors ${selected?.id===c.id?"bg-white/[0.04]":""}`}>
                <div className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background:DENSITY_COLOR[c.density] }} />
                <span className="text-white/45 text-[11px] flex-1 font-light truncate">Zone {String.fromCharCode(64+c.id)}</span>
                <span className="text-white/35 text-[10px] tabular-nums">{c.count}</span>
              </button>
            ))}
          </motion.div>
        </div>
      </div>
    </div>
  )
}
