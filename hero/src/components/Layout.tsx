import { useState } from "react"
import { Outlet, NavLink, useLocation } from "react-router-dom"
import { motion, AnimatePresence } from "framer-motion"
import {
  LayoutDashboard, ScanSearch, Package, Map, TrendingUp,
  CloudSun, BarChart3, FlaskConical, BookOpen, Menu, X, Satellite
} from "lucide-react"

const NAV = [
  { to:"/",           icon:LayoutDashboard, label:"Dashboard"   },
  { to:"/detect",     icon:ScanSearch,      label:"Detect"      },
  { to:"/batch",      icon:Package,         label:"Batch"       },
  { to:"/map",        icon:Map,             label:"Map View"    },
  { to:"/forecast",   icon:TrendingUp,      label:"Forecast"    },
  { to:"/weather",    icon:CloudSun,        label:"Weather"     },
  { to:"/results",    icon:BarChart3,       label:"Results"     },
  { to:"/algorithms", icon:FlaskConical,    label:"Algorithms"  },
  { to:"/daa",        icon:BookOpen,        label:"DAA"         },
]

function SidebarContent({ onClose }: { onClose?: () => void }) {
  const loc = useLocation()
  return (
    <div className="flex flex-col h-full py-6">
      {/* Brand */}
      <div className="px-5 mb-8 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-lg glass-card-sm flex items-center justify-center">
            <Satellite size={14} className="text-white/60" />
          </div>
          <div>
            <p className="text-white/85 text-xs font-light tracking-[0.15em] uppercase">ATIS-XAI</p>
            <p className="text-white/25 text-[9px] tracking-widest uppercase">v2.0.0</p>
          </div>
        </div>
        {onClose && (
          <button onClick={onClose} className="text-white/30 hover:text-white/60 md:hidden">
            <X size={18} />
          </button>
        )}
      </div>

      {/* Nav */}
      <nav className="flex flex-col gap-0.5 px-3 flex-1">
        <p className="section-label px-3 mb-3">Navigation</p>
        {NAV.map(({ to, icon: Icon, label }) => {
          const active = to === "/" ? loc.pathname === "/" : loc.pathname.startsWith(to)
          return (
            <NavLink
              key={to} to={to}
              onClick={onClose}
              className={`flex items-center gap-3 px-3 py-2.5 rounded-xl text-xs font-light tracking-wide transition-all duration-200 ${active ? "nav-link-active" : "nav-link-idle"}`}
            >
              <Icon size={14} />
              {label}
            </NavLink>
          )
        })}
      </nav>

      {/* Footer */}
      <div className="px-5 pt-4 border-t border-white/[0.04]">
        <p className="text-white/15 text-[9px] tracking-widest uppercase">Aerial Traffic Intelligence</p>
        <p className="text-white/10 text-[9px] mt-0.5">with Explainable AI</p>
      </div>
    </div>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)

  return (
    <div className="flex h-screen overflow-hidden" style={{ background:"#010101" }}>

      {/* Desktop sidebar */}
      <aside className="hidden md:flex flex-col glass-sidebar w-52 shrink-0">
        <SidebarContent />
      </aside>

      {/* Mobile drawer */}
      <AnimatePresence>
        {open && (
          <>
            <motion.div
              initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}
              className="fixed inset-0 z-40 md:hidden"
              style={{ background:"rgba(0,0,0,0.6)" }}
              onClick={() => setOpen(false)}
            />
            <motion.aside
              initial={{ x:-220 }} animate={{ x:0 }} exit={{ x:-220 }}
              transition={{ type:"spring", stiffness:300, damping:30 }}
              className="fixed left-0 top-0 bottom-0 z-50 w-52 glass-sidebar md:hidden"
            >
              <SidebarContent onClose={() => setOpen(false)} />
            </motion.aside>
          </>
        )}
      </AnimatePresence>

      {/* Main */}
      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        {/* Mobile topbar */}
        <div className="md:hidden flex items-center gap-3 px-4 py-3 border-b border-white/[0.05]">
          <button onClick={() => setOpen(true)} className="text-white/40 hover:text-white/70">
            <Menu size={20} />
          </button>
          <div className="flex items-center gap-2">
            <Satellite size={13} className="text-white/40" />
            <span className="text-white/60 text-xs tracking-widest uppercase">ATIS-XAI</span>
          </div>
        </div>

        {/* Page content */}
        <main className="flex-1 overflow-y-auto">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
