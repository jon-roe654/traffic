import { useState, useRef } from "react"
import { motion, AnimatePresence } from "framer-motion"
import { BookOpen, ChevronLeft, ChevronRight, Play, RotateCcw } from "lucide-react"
import { useInView } from "framer-motion"

function StepControls({ step,max,set,label }:{ step:number;max:number;set:(n:number)=>void;label:string }) {
  return (
    <div className="flex items-center gap-3 flex-wrap justify-center">
      <button onClick={()=>set(0)} className="w-7 h-7 rounded-xl glass-card-sm flex items-center justify-center text-white/35 hover:text-white/70"><RotateCcw size={11}/></button>
      <button disabled={step===0} onClick={()=>set(step-1)} className="w-7 h-7 rounded-xl glass-card-sm flex items-center justify-center text-white/35 hover:text-white/70 disabled:opacity-30"><ChevronLeft size={13}/></button>
      <span className="text-white/30 text-[10px] tracking-widest uppercase min-w-[120px] text-center">{label}</span>
      <button disabled={step===max} onClick={()=>set(step+1)} className="w-7 h-7 rounded-xl glass-card-sm flex items-center justify-center text-white/35 hover:text-white/70 disabled:opacity-30"><ChevronRight size={13}/></button>
      <button onClick={()=>set(max)} className="w-7 h-7 rounded-xl glass-card-sm flex items-center justify-center text-white/35 hover:text-white/70"><Play size={11}/></button>
    </div>
  )
}

function MergeSortViz() {
  const arr0=[38,14,52,27,8,43,19,61]
  const [step,setStep]=useState(0); const MAX=7
  const sorted=[...arr0].sort((a,b)=>a-b); const mx=Math.max(...arr0)
  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-end justify-center gap-1.5 h-36">
        {arr0.map((v,i)=>{ const tv=sorted[i]; const cur=Math.round(v+(tv-v)*(step/MAX)); return (
          <motion.div key={i} className="flex flex-col items-center gap-1" style={{ width:26 }}>
            <span className="text-white/35" style={{ fontSize:8 }}>{cur}</span>
            <motion.div className="w-full rounded-t-sm"
              animate={{ height:`${(cur/mx)*130}px`, background:step===MAX?"rgba(160,255,200,0.55)":step>0?"rgba(255,255,255,0.35)":"rgba(255,255,255,0.12)" }}
              transition={{ duration:0.4 }}/>
          </motion.div>
        )})}
      </div>
      <StepControls step={step} max={MAX} set={setStep} label={step===0?"Unsorted":step===MAX?"Sorted":`Pass ${step}/${MAX}`}/>
    </div>
  )
}

function BFSViz() {
  const GS=6; const [step,setStep]=useState(0)
  const WALLS=new Set(["1,2","2,2","3,2","3,3","4,3"])
  const order:[number,number][]=[[0,0],[0,1],[1,0],[0,2],[2,0],[1,1],[0,3],[3,0],[2,1],[1,2],[0,4],[4,0],[3,1],[2,2],[1,3],[0,5],[5,0],[4,1],[3,2],[2,3],[1,4],[5,1],[4,2],[3,3],[5,2],[4,3],[5,3],[5,4],[4,4],[5,5]]
  const visited=new Set(order.slice(0,step).map(([r,c])=>`${r},${c}`)); const sz=36
  return (
    <div className="flex flex-col gap-4 items-center">
      <div className="grid gap-0.5" style={{ gridTemplateColumns:`repeat(${GS},${sz}px)` }}>
        {Array.from({length:GS},(_,r)=>Array.from({length:GS},(_,c)=>{
          const k=`${r},${c}`; const isWall=WALLS.has(k); const isStart=r===0&&c===0; const isEnd=r===5&&c===5
          const isVis=visited.has(k); const isCur=order[step-1]&&order[step-1][0]===r&&order[step-1][1]===c
          return (
            <motion.div key={k} className="flex items-center justify-center rounded text-[9px] font-light"
              style={{ width:sz,height:sz,background:isWall?"rgba(255,255,255,0.04)":isStart||isEnd?"rgba(255,255,255,0.65)":isCur?"rgba(255,100,100,0.65)":isVis?"rgba(160,255,180,0.4)":"rgba(255,255,255,0.03)" }}
              animate={{ background:isWall?"rgba(255,255,255,0.04)":isStart||isEnd?"rgba(255,255,255,0.65)":isCur?"rgba(255,100,100,0.65)":isVis?"rgba(160,255,180,0.4)":"rgba(255,255,255,0.03)" }}
              transition={{ duration:0.15 }}>
              {isStart?"S":isEnd?"E":isWall?"█":""}
            </motion.div>
          )
        }))}
      </div>
      <StepControls step={step} max={order.length} set={setStep} label={`Visited ${step} cells`}/>
    </div>
  )
}

function KnapViz() {
  const items=[{n:"Camera",w:2,v:6},{n:"Drone",w:2,v:10},{n:"Sensor",w:3,v:12},{n:"Battery",w:1,v:3},{n:"Cable",w:4,v:5}]
  const CAP=5; const [step,setStep]=useState(0)
  const dp=Array.from({length:items.length+1},()=>Array(CAP+1).fill(0))
  const steps:[number,number][]=[]
  for(let i=1;i<=items.length;i++) for(let j=0;j<=CAP;j++){
    steps.push([i,j]); dp[i][j]=items[i-1].w>j?dp[i-1][j]:Math.max(dp[i-1][j],dp[i-1][j-items[i-1].w]+items[i-1].v)
  }
  const cur=steps[Math.min(step,steps.length-1)]||[-1,-1]; const cW=36,cH=26
  return (
    <div className="flex flex-col gap-4 items-center overflow-x-auto">
      <svg viewBox={`0 0 ${(CAP+2)*cW} ${(items.length+2)*cH}`} style={{ maxWidth:"100%",height:"auto" }}>
        {Array.from({length:CAP+1},(_,j)=><text key={j} x={(j+1.5)*cW} y={cH*0.7} fontSize="7" fill="rgba(255,255,255,0.4)" textAnchor="middle" fontFamily="sans-serif">w={j}</text>)}
        {items.map((it,i)=><text key={i} x={cW*0.5} y={(i+2)*cH-cH*0.3} fontSize="6" fill="rgba(255,255,255,0.35)" textAnchor="middle" fontFamily="sans-serif">{it.n.slice(0,3)}</text>)}
        {dp.map((row,r)=>row.map((val,c)=>{ const x=(c+1)*cW,y=(r+1)*cH,isCur=r===cur[0]&&c===cur[1]; return (
          <g key={`${r}-${c}`}>
            <rect x={x+1} y={y+1} width={cW-2} height={cH-2} rx="3" fill={isCur?"rgba(255,100,100,0.65)":val>0?"rgba(255,255,255,0.07)":"rgba(255,255,255,0.02)"} stroke={isCur?"rgba(255,255,255,0.7)":"rgba(255,255,255,0.05)"} strokeWidth="0.5"/>
            <text x={x+cW/2} y={y+cH/2+2.5} fontSize="7" fill={isCur?"#fff":val>0?"rgba(255,255,255,0.75)":"rgba(255,255,255,0.15)"} textAnchor="middle" fontFamily="sans-serif">{val||""}</text>
          </g>
        )}))}
      </svg>
      <StepControls step={step} max={steps.length} set={setStep} label={step===steps.length?`Optimal: ${dp[items.length][CAP]}`:`Step ${step+1}`}/>
    </div>
  )
}

const TABS=[
  { id:"merge",label:"Merge Sort",paradigm:"Divide & Conquer",comp:"O(n log n)",space:"O(n)",viz:<MergeSortViz/>,
    why:"Guarantees O(n log n) worst-case. Stable ordering preserves detection result order when sorting by timestamp or confidence.",
    pseudo:`mergeSort(arr, l, r):
  if l >= r: return
  m = (l + r) // 2
  mergeSort(arr, l, m)
  mergeSort(arr, m+1, r)
  merge(arr, l, m, r)`},
  { id:"bfs",label:"BFS",paradigm:"Graph Traversal",comp:"O(V+E)",space:"O(V)",viz:<BFSViz/>,
    why:"Finds shortest hop-path in unweighted graphs. Used in ATIS-XAI to trace vehicle trajectories across detection frames.",
    pseudo:`bfs(grid, start, end):
  queue = deque([start])
  visited = {start}
  while queue:
    cell = queue.popleft()
    if cell == end: return path
    for nb in adj(cell):
      if nb not in visited:
        visited.add(nb); queue.append(nb)`},
  { id:"knap",label:"0/1 Knapsack",paradigm:"Dynamic Programming",comp:"O(n·W)",space:"O(n·W)",viz:<KnapViz/>,
    why:"Solves sensor payload selection: given weight/power constraints on a drone, which sensors maximise detection quality? DP guarantees the global optimum.",
    pseudo:`knapsack(items, W):
  dp[0..n][0..W] = 0
  for i in 1..n:
    for w in 0..W:
      if items[i].w > w: dp[i][w] = dp[i-1][w]
      else: dp[i][w] = max(dp[i-1][w],
          dp[i-1][w-items[i].w] + items[i].v)`},
  { id:"dijk",label:"Dijkstra's",paradigm:"Shortest Path",comp:"O((V+E)logV)",space:"O(V)",viz:(
    <div className="flex items-center justify-center min-h-[120px]">
      <p className="text-white/25 text-xs text-center font-light">Finds minimum-cost path<br/>in weighted traffic graphs.</p>
    </div>),
    why:"Finds minimum-cost route in weighted graphs. Used for route planning across road segments where edge weights represent travel time.",
    pseudo:`dijkstra(G, src):
  dist = {v: inf for v in G}; dist[src]=0; pq=[(0,src)]
  while pq:
    d, u = heappop(pq)
    for v, w in adj[u]:
      if dist[u]+w < dist[v]:
        dist[v]=dist[u]+w; heappush(pq,(dist[v],v))`},
  { id:"nq",label:"N-Queens",paradigm:"Backtracking",comp:"O(n!)",space:"O(n)",viz:(
    <div className="flex items-center justify-center min-h-[120px]">
      <p className="text-white/25 text-xs text-center font-light">Systematic backtracking<br/>for constraint satisfaction.<br/>Models multi-drone coverage.</p>
    </div>),
    why:"Demonstrates systematic constraint satisfaction — same logic as placing N drones on a grid such that no two drones cover the same corridor.",
    pseudo:`solve(row):
  if row == N: record solution; return
  for col in 0..N-1:
    if safe(row, col):
      queens[row] = col
      solve(row+1)
      queens[row] = -1  # backtrack`},
]

export default function DAAPage() {
  const [active,setActive]=useState(0); const tab=TABS[active]
  return (
    <div className="min-h-full px-6 py-8 md:px-10 max-w-5xl mx-auto">
      <motion.div initial={{ opacity:0, y:12 }} animate={{ opacity:1, y:0 }} className="mb-8">
        <p className="section-label mb-1">Design & Analysis of Algorithms</p>
        <h1 className="font-garamond text-white text-3xl sm:text-4xl font-light tracking-tight">DAA Explorer</h1>
      </motion.div>

      {/* Tab bar */}
      <motion.div initial={{ opacity:0 }} animate={{ opacity:1 }} transition={{ delay:0.1 }}
        className="glass-card p-1.5 flex gap-1 mb-6 overflow-x-auto" style={{ scrollbarWidth:"none" }}>
        {TABS.map((t,i)=>(
          <button key={t.id} onClick={()=>setActive(i)}
            className={`px-4 py-2.5 rounded-xl text-[11px] tracking-[0.1em] uppercase font-light whitespace-nowrap transition-all flex-1 min-w-max ${active===i?"pill-active":"pill-idle hover:text-white/50"}`}>
            {t.label}
          </button>
        ))}
      </motion.div>

      <AnimatePresence mode="wait">
        <motion.div key={tab.id} initial={{ opacity:0, y:10 }} animate={{ opacity:1, y:0 }} exit={{ opacity:0, y:-6 }} transition={{ duration:0.25 }}
          className="flex flex-col gap-5">
          <div className="flex flex-wrap gap-2 items-center">
            <span className="badge">{tab.paradigm}</span>
            <span className="badge">Time: {tab.comp}</span>
            <span className="badge">Space: {tab.space}</span>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="flex flex-col gap-4">
              <div className="glass-card p-5">
                <div className="flex items-center gap-2 mb-3">
                  <BookOpen size={13} className="text-white/30"/>
                  <p className="section-label">Why this algorithm?</p>
                </div>
                <p className="text-white/50 text-xs leading-relaxed font-light">{tab.why}</p>
              </div>
              <div className="glass-card p-5">
                <p className="section-label mb-3">Pseudocode</p>
                <pre className="text-white/55 text-[11px] leading-relaxed font-mono overflow-x-auto whitespace-pre-wrap">{tab.pseudo}</pre>
              </div>
            </div>
            <div className="glass-card p-5">
              <p className="section-label mb-4">Interactive Simulation</p>
              {tab.viz}
            </div>
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  )
}
