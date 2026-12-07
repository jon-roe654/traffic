import { useState, useRef, useCallback } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { Upload, Package, Download, X, Loader, AlertCircle, CheckCircle } from "lucide-react"
import { API_BASE } from "../App"

const ENGINES = ["OpenCV","YOLOv8n","YOLOv8s","AerialFusion"]

interface BatchResult {
  filename:string; count?:number; time?:number; conf_avg?:number;
  annotated?:string; error?:string
}

export default function BatchPage() {
  const [files, setFiles]   = useState<File[]>([])
  const [engine, setEngine] = useState("AerialFusion")
  const [conf, setConf]     = useState(0.25)
  const [loading, setLoading]   = useState(false)
  const [results, setResults]   = useState<BatchResult[]>([])
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState("")
  const [drag, setDrag]   = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const addFiles = useCallback((incoming: FileList | null) => {
    if (!incoming) return
    const imgs = Array.from(incoming).filter(f=>f.type.startsWith("image/")).slice(0,20)
    setFiles(prev => [...prev, ...imgs].slice(0,20))
  }, [])

  const run = async () => {
    if (!files.length) return
    setLoading(true); setError(""); setResults([]); setProgress(0)
    const all: BatchResult[] = []
    for (let i=0;i<files.length;i++) {
      try {
        const fd = new FormData()
        fd.append("files", files[i])
        fd.append("engine", engine)
        fd.append("conf_thresh", String(conf))
        const r = await fetch(`${API_BASE}/api/batch`, { method:"POST", body:fd })
        if (!r.ok) throw new Error(`API ${r.status}`)
        const data = await r.json()
        all.push(...(data.results || [{ filename:files[i].name, error:"no result" }]))
      } catch(e:any) {
        all.push({ filename:files[i].name, error:e.message })
      }
      setProgress(Math.round(((i+1)/files.length)*100))
    }
    setResults(all)
    setLoading(false)
  }

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(results, null, 2)], { type:"application/json" })
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob)
    a.download = "atis_batch_results.json"; a.click()
  }

  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Batch Processing</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">Batch Analysis</h1>
      </motion.div>

      {/* Config */}
      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.08 }}
        className="glass-card p-5 mb-5 flex flex-wrap gap-6 items-end">
        <div className="flex flex-col gap-2 flex-1 min-w-[160px]">
          <p className="section-label">Engine</p>
          <div className="flex flex-wrap gap-2">
            {ENGINES.map(e=>(
              <button key={e} onClick={()=>setEngine(e)}
                className={`px-3 py-1.5 rounded-xl text-[11px] tracking-wide uppercase font-light transition-all ${engine===e?"pill-active":"pill-idle hover:text-white/50"}`}>{e}</button>
            ))}
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <div className="flex justify-between">
            <p className="section-label">Confidence</p>
            <span className="text-white/50 text-[10px] tabular-nums">{conf.toFixed(2)}</span>
          </div>
          <input type="range" min="0.05" max="0.90" step="0.05" value={conf}
            onChange={e=>setConf(Number(e.target.value))} className="w-40 accent-white/60 h-0.5 cursor-pointer" />
        </div>
      </motion.div>

      {/* Drop zone */}
      <motion.div initial={{ opacity:0, y:8 }} animate={{ opacity:1, y:0 }} transition={{ delay:0.12 }}
        className={`drop-zone p-8 mb-5 flex flex-col items-center gap-4 cursor-pointer ${drag?"drag-over":""}`}
        onDragOver={e=>{e.preventDefault();setDrag(true)}}
        onDragLeave={()=>setDrag(false)}
        onDrop={e=>{e.preventDefault();setDrag(false);addFiles(e.dataTransfer.files)}}
        onClick={()=>inputRef.current?.click()}>
        <input ref={inputRef} type="file" accept="image/*" multiple className="hidden"
          onChange={e=>addFiles(e.target.files)} />
        <Upload size={28} className="text-white/20" />
        <p className="text-white/45 text-sm font-light text-center">
          {files.length>0 ? `${files.length} image${files.length>1?"s":""} queued — add more or run` : "Drop up to 20 aerial images or click to browse"}
        </p>
      </motion.div>

      {/* File list */}
      <AnimatePresence>
        {files.length>0 && (
          <motion.div initial={{ opacity:0, height:0 }} animate={{ opacity:1, height:"auto" }} exit={{ opacity:0, height:0 }}
            className="glass-card p-4 mb-5">
            <div className="flex items-center justify-between mb-3">
              <p className="section-label">Queue ({files.length}/20)</p>
              <button onClick={()=>setFiles([])} className="text-white/25 text-[10px] uppercase tracking-wide hover:text-white/50">Clear all</button>
            </div>
            <div className="flex flex-wrap gap-2 max-h-24 overflow-y-auto">
              {files.map((f,i)=>(
                <div key={i} className="glass-card-sm px-3 py-1.5 flex items-center gap-2">
                  <span className="text-white/55 text-[10px] font-light max-w-[100px] truncate">{f.name}</span>
                  <button onClick={()=>setFiles(prev=>prev.filter((_,j)=>j!==i))} className="text-white/25 hover:text-white/50">
                    <X size={9} />
                  </button>
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Progress */}
      {loading && (
        <div className="glass-card p-5 mb-5">
          <div className="flex items-center gap-3 mb-3">
            <Loader size={12} className="text-white/40 animate-spin" />
            <p className="text-white/50 text-xs font-light">Processing {files.length} images…</p>
            <span className="text-white/40 text-xs tabular-nums ml-auto">{progress}%</span>
          </div>
          <div className="progress-bar-track">
            <div className="progress-bar-fill transition-all duration-500" style={{ width:`${progress}%` }} />
          </div>
        </div>
      )}

      {/* Run + Export */}
      <div className="flex gap-3 mb-6">
        <motion.button initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:0.18 }}
          onClick={run} disabled={!files.length||loading}
          className="liquid-glass rounded-2xl py-3.5 px-8 text-white/85 text-sm tracking-[0.15em] uppercase font-light flex items-center gap-2 flex-1 justify-center">
          {loading ? <Loader size={13} className="animate-spin" /> : <Package size={13} />}
          {loading ? "Processing…" : "Run Batch"}
        </motion.button>
        {results.length>0 && (
          <button onClick={exportJson}
            className="glass-card-sm px-5 py-3.5 text-white/50 text-xs uppercase tracking-wide hover:text-white/70 flex items-center gap-2 transition-colors">
            <Download size={12} /> Export JSON
          </button>
        )}
      </div>

      {/* Results grid */}
      {results.length>0 && (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
          {results.map((r,i)=>(
            <motion.div key={i} initial={{ opacity:0, scale:0.95 }} animate={{ opacity:1, scale:1 }} transition={{ delay:i*0.04 }}
              className={`glass-card overflow-hidden ${r.error?"opacity-60":""}`}>
              {r.annotated ? (
                <img src={`data:image/jpeg;base64,${r.annotated}`} alt={r.filename} className="w-full h-28 object-cover" />
              ) : (
                <div className="w-full h-28 flex items-center justify-center">
                  {r.error ? <AlertCircle size={20} className="text-red-400/40" /> : <CheckCircle size={20} className="text-white/15" />}
                </div>
              )}
              <div className="p-3">
                <p className="text-white/50 text-[10px] truncate mb-1 font-light">{r.filename}</p>
                {r.error ? (
                  <p className="text-red-400/50 text-[10px]">Failed</p>
                ) : (
                  <div className="flex justify-between">
                    <span className="text-white/55 text-[10px]">{r.count} vehicles</span>
                    <span className="text-white/30 text-[10px] tabular-nums">{r.time}s</span>
                  </div>
                )}
              </div>
            </motion.div>
          ))}
        </div>
      )}

      {!results.length && !loading && (
        <div className="glass-card p-10 flex flex-col items-center gap-4 text-center">
          <Package size={32} className="text-white/10" />
          <p className="text-white/25 text-sm font-light">Upload images and run batch to see results</p>
        </div>
      )}
    </div>
  )
}
