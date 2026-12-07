import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion, AnimatePresence, useInView } from 'framer-motion'
import { Menu, X } from 'lucide-react'

const VIDEO_URL = 'https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260619_191346_9d19d66e-86a4-47f7-8dc6-712c1788c3b2.mp4'
const NAV_LINKS  = ['Detect', 'Forecast', 'Algorithms', 'Results']
const NAV_ROUTES = ['/detect', '/forecast', '/algorithms', '/results']

function StaggeredFade({ text }: { text: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true })
  const container = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } }
  const ch = { hidden: { opacity: 0 }, show: { opacity: 1 } }
  return (
    <motion.span ref={ref} variants={container} initial="hidden" animate={inView ? 'show' : 'hidden'}>
      {text.split('').map((c, i) => <motion.span key={i} variants={ch}>{c === ' ' ? '\u00a0' : c}</motion.span>)}
    </motion.span>
  )
}

export default function HeroPage() {
  const [menuOpen, setMenuOpen] = useState(false)
  const navigate = useNavigate()

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#010101]">
      <video className="absolute inset-0 h-full w-full object-cover" src={VIDEO_URL} autoPlay muted loop playsInline />
      <div className="absolute inset-0 bg-black/40" />
      <div className="absolute inset-0 bg-gradient-to-b from-transparent via-transparent to-black/60" />

      <nav className="relative z-20 flex items-center justify-between md:justify-center px-6 sm:px-10 py-7">
        <span className="font-garamond text-white font-light uppercase text-sm tracking-[0.28em] md:absolute md:left-10">ATIS·XAI</span>
        <div className="hidden md:flex items-center gap-10">
          {NAV_LINKS.map((link, i) => (
            <button key={link} onClick={() => navigate(NAV_ROUTES[i])}
              className="text-white/75 uppercase text-[11px] tracking-[0.22em] font-light hover:text-white transition-colors duration-300">{link}</button>
          ))}
        </div>
        <button className="md:hidden text-white" onClick={() => setMenuOpen(v => !v)}>
          {menuOpen ? <X size={22} /> : <Menu size={22} />}
        </button>
      </nav>

      <AnimatePresence>
        {menuOpen && (
          <motion.div className="mobile-menu-glass fixed top-[68px] left-4 right-4 z-50 md:hidden rounded-2xl py-8 flex flex-col items-center gap-5"
            initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.25 }}>
            {NAV_LINKS.map((link, i) => (
              <motion.button key={link} className="text-white/90 uppercase text-sm tracking-[0.25em] font-light hover:text-white"
                initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.04 + i * 0.06 }}
                onClick={() => { setMenuOpen(false); navigate(NAV_ROUTES[i]) }}>{link}</motion.button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>

      <div className="relative z-10 flex h-full flex-col items-center justify-center text-center px-5 -mt-16">
        <motion.p className="section-label mb-6 tracking-[0.35em]"
          initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.2 }}>
          Aerial Traffic Intelligence System
        </motion.p>
        <h1 className="font-garamond text-white font-normal tracking-tight mb-6 sm:mb-8 text-5xl sm:text-7xl md:text-8xl lg:text-[7rem]" style={{ lineHeight: 1.06 }}>
          <span className="block"><StaggeredFade text="WITNESS THE" /></span>
          <span className="block"><StaggeredFade text="HIDDEN REALM" /></span>
        </h1>
        <motion.p className="text-white/60 font-light leading-relaxed max-w-sm sm:max-w-md mb-10 text-sm sm:text-base"
          initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 1.6 }}>
          Explainable AI for aerial vehicle detection.<br className="hidden sm:inline" />
          Multi-engine fusion, altitude-aware, fully interpretable.
        </motion.p>
        <motion.div className="flex gap-4 flex-wrap justify-center"
          initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8, delay: 2.0 }}>
          <button className="liquid-glass rounded-full px-8 py-3.5 text-white/90 uppercase font-light text-[11px] tracking-[0.2em]"
            onClick={() => navigate('/detect')}>Begin Detection</button>
          <button className="rounded-full px-8 py-3.5 text-white/45 uppercase font-light text-[11px] tracking-[0.2em] border border-white/10 hover:border-white/25 hover:text-white/70 transition-all duration-300"
            onClick={() => navigate('/algorithms')}>Explore Algorithms</button>
        </motion.div>
      </div>
    </div>
  )
}
