import { useState, useRef, useCallback, useEffect } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Upload, ScanSearch, X, AlertCircle, CheckCircle, Loader } from "lucide-react"
import { API_BASE } from "../App"

const DEFAULT_ENGINES = ["OpenCV","YOLOv8n","YOLOv8s","AerialFusion"]

interface Detection { label:string; conf:number; x:number; y:number; w:number; h:number }
interface Result { engine:string; count:number; time:number; conf_avg:number; detections:Detection[]; annotated:string }

export default function DetectPage() {
  const [file, setFile]   = useState<File|null>(null)
  const [preview, setPrev]= useState<string>("")
  const [engine, setEngine] = useState("AerialFusion")
  const [engines, setEngines] = useState<string[]>(DEFAULT_ENGINES)
  const [conf, setConf]   = useState(0.25)
  const [loading, setLoading] = useState(false)
  const [result, setResult]   = useState<Result|null>(null)
  const [error, setError]     = useState("")
  const [drag, setDrag]   = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    fetch(`${API_BASE}/api/models`)
      .then(r => r.ok ? r.json() : null)
      .then(d => {
        if (d?.models?.length) {
          setEngines(d.models.filter((m: string) => m !== "YOLOv8m" && m !== "YOLOv8l"))
          if (d.default) setEngine(d.default)
        }
      })
      .catch(() => {})
  }, [])

  const handleFile = useCallback((f: File) => {
    setFile(f); setResult(null); setError("")
    setPrev(URL.createObjectURL(f))
  }, [])

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDrag(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type.startsWith("image/")) handleFile(f)
  }

  const run = async () => {
    if (!file) return
    setLoading(true); setError(""); setResult(null)
    try {
      const fd = new FormData()
      fd.append("file", file)
      fd.append("engine", engine)
      fd.append("conf_thresh", String(conf))
      const r = await fetch(`${API_BASE}/api/detect`, { method:"POST", body:fd })
      if (!r.ok) throw new Error(`API error ${r.status}`)
      setResult(await r.json())
    } catch(e:any) {
      setError(e.message || "Detection failed. Is api.py running?")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-6xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Detection Studio</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Detect Vehicles</h1>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: Upload + Config */}
        <div className="flex flex-col gap-5">
          {/* Drop zone */}
          <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.08 }}>
            <div
              className={`drop-zone p-8 flex flex-col items-center justify-center gap-4 cursor-pointer min-h-[200px] ${drag?"drag-over":""}`}
              onDragOver={e=>{e.preventDefault();setDrag(true)}}
              onDragLeave={()=>setDrag(false)}
              onDrop={onDrop}
              onClick={()=>inputRef.current?.click()}
            >
              <input ref={inputRef} type="file" accept="image/*" className="hidden"
                onChange={e=>e.target.files?.[0]&&handleFile(e.target.files[0])} />
              {preview ? (
                <div className="relative w-full">
                  <img src={preview} alt="preview" className="w-full rounded-xl object-contain max-h-48" />
                  <button onClick={e=>{e.stopPropagation();setFile(null);setPrev("");setResult(null)}}
                    className="absolute top-2 right-2 w-6 h-6 rounded-full glass-card-sm flex items-center justify-center">
                    <X size={11} className="text-white/60" />
                  </button>
                  <p className="text-white/40 text-xs text-center mt-2 font-light">{file?.name}</p>
                </div>
              ) : (
                <>
                  <Upload size={28} className="text-white/20" />
                  <div className="text-center">
                    <p className="text-white/50 text-sm font-light">Drop an aerial image or click to browse</p>
                    <p className="text-white/25 text-xs mt-1">JPG · PNG · TIFF · BMP · WebP</p>
                  </div>
                </>
              )}
            </div>
          </motion.div>

          {/* Engine selector */}
          <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.13 }} className="glass-card p-5">
            <p className="section-label mb-3">Detection Engine</p>
            <div className="flex gap-2 flex-wrap">
              {engines.map(e => (
                <button key={e} onClick={()=>setEngine(e)}
                  className={`px-3 py-1.5 rounded-xl text-[11px] tracking-wide uppercase font-light transition-all ${engine===e?"pill-active":"pill-idle hover:text-white/50"}`}>
                  {e}
                </button>
              ))}
            </div>
          </motion.div>

          {/* Confidence slider */}
          <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.17 }} className="glass-card p-5">
            <div className="flex items-center justify-between mb-3">
              <p className="section-label">Confidence Threshold</p>
              <span className="text-white/60 text-xs font-light tabular-nums">{conf.toFixed(2)}</span>
            </div>
            <input type="range" min="0.05" max="0.90" step="0.05" value={conf}
              onChange={e=>setConf(Number(e.target.value))}
              className="w-full accent-white/60 h-0.5 cursor-pointer" />
            <div className="flex justify-between mt-1">
              <span className="text-white/20 text-[10px]">0.05 Sensitive</span>
              <span className="text-white/20 text-[10px]">0.90 Strict</span>
            </div>
          </motion.div>

          {/* Run button */}
          <motion.button initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.2 }}
            onClick={run} disabled={!file||loading}
            className="liquid-glass rounded-2xl py-4 text-white/85 text-sm tracking-[0.15em] uppercase font-light flex items-center justify-center gap-2">
            {loading ? <><Loader size={14} className="animate-spin" /> Analysing…</> : <><ScanSearch size={14} /> Run Detection</>}
          </motion.button>
        </div>

        {/* Right: Results */}
        <div className="flex flex-col gap-5">
          <AnimatePresence mode="wait">
            {error && (
              <motion.div key="err" initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0 }}
                className="glass-card p-4 flex items-start gap-3" style={{ borderColor:"rgba(239,68,68,0.25)" }}>
                <AlertCircle size={14} className="text-red-400/60 shrink-0 mt-0.5" />
                <p className="text-white/50 text-xs font-light leading-relaxed">{error}</p>
              </motion.div>
            )}

            {result && (
              <motion.div key="res" initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} className="flex flex-col gap-4">
                {/* Annotated image */}
                <div className="glass-card p-4">
                  <p className="section-label mb-3">Annotated Output</p>
                  <img src={`data:image/jpeg;base64,${result.annotated}`} alt="annotated"
                    className="w-full rounded-xl object-contain max-h-64" />
                </div>

                {/* Metrics */}
                <div className="grid grid-cols-4 gap-3">
                  {[
                    { label:"Vehicles", value:result.count },
                    { label:"Avg Conf", value:result.conf_avg.toFixed(2) },
                    { label:"Engine", value:result.engine },
                    { label:"Time", value:`${result.time}s` },
                  ].map(m => (
                    <div key={m.label} className="glass-card-sm p-3 text-center">
                      <p className="section-label mb-1">{m.label}</p>
                      <p className="text-white/75 text-xs font-light tabular-nums">{m.value}</p>
                    </div>
                  ))}
                </div>

                {/* Detection list */}
                {result.detections.length > 0 && (
                  <div className="glass-card p-5">
                    <p className="section-label mb-3">Detections ({result.detections.length})</p>
                    <div className="flex flex-col gap-2 max-h-52 overflow-y-auto pr-1">
                      {result.detections.map((d,i) => (
                        <div key={i} className="flex items-center gap-3">
                          <span className="text-white/30 text-[10px] tabular-nums w-5">{i+1}</span>
                          <span className="text-white/60 text-xs font-light flex-1">{d.label}</span>
                          <div className="progress-bar-track w-20">
                            <div className="progress-bar-fill" style={{ width:`${d.conf*100}%` }} />
                          </div>
                          <span className="text-white/50 text-[10px] tabular-nums w-8">{(d.conf*100).toFixed(0)}%</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {result.count === 0 && (
                  <div className="glass-card p-5 flex items-center gap-3">
                    <CheckCircle size={13} className="text-white/30" />
                    <p className="text-white/35 text-xs font-light">No vehicles detected at conf ≥ {conf.toFixed(2)}. Try lowering the threshold.</p>
                  </div>
                )}
              </motion.div>
            )}

            {!result && !error && (
              <motion.div key="empty" initial={{ opacity:0 }} animate={{ opacity:1 }}
                className="glass-card p-10 flex flex-col items-center justify-center gap-4 text-center min-h-[200px]">
                <ScanSearch size={32} className="text-white/10" />
                <p className="text-white/25 text-sm font-light">Upload an image and run detection to see results here</p>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  )
}
