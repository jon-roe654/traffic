import { useState, useEffect } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { ChevronDown, FlaskConical } from "lucide-react"
import { API_BASE } from "../App"

type Algo = {
  id: string; badge: string; tc: string; sc: string; title: string; why: string; steps: string[]
}

function AlgoCard({ algo }: { algo: Algo }) {
  const [open,setOpen] = useState(false)
  return (
    <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} className="glass-card overflow-hidden">
      <button className="w-full text-left p-5 flex items-center justify-between" onClick={()=>setOpen(v=>!v)}>
        <div className="flex items-center gap-3 flex-wrap">
          <span className="badge">{algo.badge}</span>
          <span className="text-white/75 text-sm font-light">{algo.title}</span>
        </div>
        <motion.div animate={{ rotate:open?180:0 }} transition={{ duration:0.2 }}>
          <ChevronDown size={14} className="text-white/30 shrink-0 ml-3"/>
        </motion.div>
      </button>
      <AnimatePresence>
        {open && (
          <motion.div initial={{ height:0, opacity:0 }} animate={{ height:"auto", opacity:1 }} exit={{ height:0, opacity:0 }} transition={{ duration:0.25 }}>
            <div className="px-5 pb-5 border-t border-white/[0.05] pt-5">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="flex flex-col gap-4">
                  <div className="flex gap-3">
                    {[{label:"Time",value:algo.tc},{label:"Space",value:algo.sc}].map(({label,value})=>(
                      <div key={label} className="glass-card-sm px-4 py-2.5">
                        <p className="section-label">{label}</p>
                        <p className="text-white/70 text-sm font-light mt-0.5 font-mono">{value}</p>
                      </div>
                    ))}
                  </div>
                  <div>
                    <p className="section-label mb-2">Why this algorithm?</p>
                    <p className="text-white/50 text-xs leading-relaxed font-light">{algo.why}</p>
                  </div>
                  <div>
                    <p className="section-label mb-2">Steps</p>
                    <ol className="flex flex-col gap-2">
                      {algo.steps.map((s,i)=>(
                        <li key={i} className="flex gap-3 items-start">
                          <span className="w-5 h-5 rounded-full border border-white/10 flex items-center justify-center text-[10px] text-white/30 shrink-0 mt-0.5">{i+1}</span>
                          <span className="text-white/50 text-[11px] leading-relaxed font-light">{s}</span>
                        </li>
                      ))}
                    </ol>
                  </div>
                </div>
                <div className="glass-card-sm p-4 flex items-center justify-center min-h-[130px]">
                  <p className="text-white/20 text-xs text-center font-light">
                    Upload an image in the<br/>Detect tab to see live output
                  </p>
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}

export default function AlgoPage() {
  const [algos, setAlgos] = useState<Algo[]>([])

  useEffect(() => {
    fetch(`${API_BASE}/api/algorithms`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.algorithms) {
          setAlgos(d.algorithms.map((a: any) => ({
            id: a.id, badge: a.badge, title: a.title, why: a.why, steps: a.steps,
            tc: a.time_complexity, sc: a.space_complexity,
          })))
        }
      })
      .catch(() => {})
  }, [])

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-4xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Explainability Suite</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Algorithm Walkthrough</h1>
      </motion.div>
      <motion.div initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:0.08 }} className="flex items-center gap-3 mb-6">
        <FlaskConical size={13} className="text-white/25"/>
        <p className="text-white/35 text-sm font-light">Each algorithm is an independent detection pass in the ATIS-XAI pipeline. Click to expand.</p>
      </motion.div>
      <div className="flex flex-col gap-3">
        {algos.map((a,i)=>(
          <motion.div key={a.id} initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.06+i*0.05 }}>
            <AlgoCard algo={a}/>
          </motion.div>
        ))}
      </div>
      <motion.div initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:0.5 }} className="glass-card p-5 mt-6">
        <p className="section-label mb-4">AerialFusion Pipeline Order</p>
        <div className="flex flex-wrap gap-2 items-center">
          {["MSER","Sobel/Canny","Saturation","Top-Hat","YOLO (altitude-aware)","NMS Fusion","SAHI refinement"].map((s,i,arr)=>(
            <div key={s} className="flex items-center gap-2">
              <span className="badge">{s}</span>
              {i<arr.length-1&&<span className="text-white/20 text-xs">→</span>}
            </div>
          ))}
        </div>
      </motion.div>
    </div>
  )
}
