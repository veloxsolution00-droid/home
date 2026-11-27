import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import logoLight from '../assets/logo_light.png'
import logoDark from '../assets/logo_dark.png'

/**
 * Interactive 3D Neural Lattice + Orbiting Satellites Core.
 * Renders a depth-sorted 3D geodesic sphere, orbiting moons, and 3D gyro rings.
 */
export default function Orb({ small = false, theme = 'dark' }) {
  const canvasRef = useRef(null)
  const pointerRef = useRef({ x: 0, y: 0, hover: false, pulse: 0 })
  const [tilt, setTilt] = useState({ rx: 0, ry: 0 })

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const size = small ? 140 : 240
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = size * dpr
    canvas.height = size * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const count = small ? 32 : 56
    const goldenAngle = Math.PI * (3 - Math.sqrt(5))
    const nodes = Array.from({ length: count }, (_, i) => {
      const y = 1 - (i / (count - 1)) * 2
      const r = Math.sqrt(Math.max(0, 1 - y * y))
      const theta = goldenAngle * i
      return {
        x: Math.cos(theta) * r,
        y,
        z: Math.sin(theta) * r,
        phase: i * 0.42,
      }
    })

    const edges = []
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dist = Math.hypot(
          nodes[i].x - nodes[j].x,
          nodes[i].y - nodes[j].y,
          nodes[i].z - nodes[j].z
        )
        if (dist < (small ? 0.76 : 0.6)) {
          edges.push([i, j])
        }
      }
    }

    const satellites = [
      { radiusMul: 1.24, speed: 1.1, tilt: 0.55, phase: 0.0, size: small ? 2.4 : 3.4 },
      { radiusMul: 1.32, speed: -0.85, tilt: -0.75, phase: 2.1, size: small ? 2.0 : 2.8 },
      { radiusMul: 1.18, speed: 1.45, tilt: 1.05, phase: 4.2, size: small ? 1.8 : 2.5 },
    ]

    let animId = 0
    let rotY = 0
    let rotX = 0.35
    const cx = size / 2
    const cy = size / 2
    const radius = small ? 46 : 78
    const focal = small ? 185 : 270
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches

    const render = now => {
      const t = (now || 0) * 0.001
      const ptr = pointerRef.current
      ptr.pulse = ptr.pulse > 0.005 ? ptr.pulse * 0.92 : 0

      if (!reducedMotion) {
        rotY += ptr.hover ? 0.008 + ptr.x * 0.018 : 0.006
        rotX += ((0.35 + (ptr.hover ? -ptr.y * 0.55 : Math.sin(t * 0.55) * 0.16)) - rotX) * 0.07
      }

      ctx.clearRect(0, 0, size, size)

      const cosY = Math.cos(rotY)
      const sinY = Math.sin(rotY)
      const cosX = Math.cos(rotX)
      const sinX = Math.sin(rotX)
      const pulseScale = 1 + ptr.pulse * 0.22

      const projected = nodes.map(n => {
        const breath = 1 + Math.sin(t * 2.1 + n.phase) * 0.04
        const r = radius * breath * pulseScale
        const x1 = n.x * cosY - n.z * sinY
        const z1 = n.x * sinY + n.z * cosY
        const y2 = n.y * cosX - z1 * sinX
        const z2 = n.y * sinX + z1 * cosX
        const scale = focal / (focal - z2 * r)
        return {
          sx: cx + x1 * r * scale,
          sy: cy + y2 * r * scale,
          z: z2,
          scale,
        }
      })

      const isDark = theme === 'dark'
      const edgeRgb = isDark ? '96, 165, 250' : '37, 99, 235'
      const cyanRgb = isDark ? '56, 189, 248' : '14, 165, 233'
      const violetRgb = isDark ? '167, 139, 250' : '99, 102, 241'

      for (let e = 0; e < edges.length; e++) {
        const a = projected[edges[e][0]]
        const b = projected[edges[e][1]]
        const avgZ = (a.z + b.z) * 0.5
        const alpha = Math.max(0.1, Math.min(isDark ? 0.62 : 0.45, (avgZ + 1) * 0.28 + ptr.pulse * 0.3))
        ctx.strokeStyle = `rgba(${edgeRgb}, ${alpha.toFixed(3)})`
        ctx.lineWidth = avgZ > 0 ? 1.35 : 0.75
        ctx.beginPath()
        ctx.moveTo(a.sx, a.sy)
        ctx.lineTo(b.sx, b.sy)
        ctx.stroke()
      }

      const order = projected
        .map((p, idx) => ({ p, idx }))
        .sort((u, v) => u.p.z - v.p.z)

      for (let k = 0; k < order.length; k++) {
        const { p, idx } = order[k]
        const depthAlpha = Math.max(0.25, Math.min(1, (p.z + 1.15) * 0.52))
        const dotR = (small ? 1.7 : 2.3) * p.scale
        const rgb = idx % 6 === 0 ? cyanRgb : idx % 9 === 0 ? violetRgb : edgeRgb
        ctx.fillStyle = `rgba(${rgb}, ${depthAlpha.toFixed(3)})`
        ctx.beginPath()
        ctx.arc(p.sx, p.sy, dotR, 0, Math.PI * 2)
        ctx.fill()
      }

      // Draw orbiting 3D satellite nodes around the geodesic lattice
      for (let s = 0; s < satellites.length; s++) {
        const sat = satellites[s]
        const ang = t * sat.speed + sat.phase
        const sr = radius * sat.radiusMul * pulseScale
        const ox = Math.cos(ang) * sr
        const oy = Math.sin(ang) * Math.sin(sat.tilt) * sr
        const oz = Math.sin(ang) * Math.cos(sat.tilt) * sr
        const scale = focal / (focal - oz)
        const sx = cx + ox * scale
        const sy = cy + oy * scale
        const satAlpha = Math.max(0.35, Math.min(1, (oz / sr + 1.2) * 0.5))

        ctx.save()
        ctx.shadowColor = `rgba(${cyanRgb}, 0.9)`
        ctx.shadowBlur = 12
        ctx.fillStyle = `rgba(${cyanRgb}, ${satAlpha.toFixed(3)})`
        ctx.beginPath()
        ctx.arc(sx, sy, sat.size * scale, 0, Math.PI * 2)
        ctx.fill()
        ctx.restore()
      }

      if (!reducedMotion) {
        animId = window.requestAnimationFrame(render)
      }
    }

    animId = window.requestAnimationFrame(render)
    return () => {
      if (animId) window.cancelAnimationFrame(animId)
    }
  }, [small, theme])

  const handlePointerMove = e => {
    const rect = e.currentTarget.getBoundingClientRect()
    const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2
    const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2
    pointerRef.current.x = nx
    pointerRef.current.y = ny
    pointerRef.current.hover = true
    setTilt({ rx: -ny * 14, ry: nx * 14 })
  }

  const handlePointerLeave = () => {
    pointerRef.current.hover = false
    setTilt({ rx: 0, ry: 0 })
  }

  const handlePulse = () => {
    pointerRef.current.pulse = 1
  }

  return (
    <motion.div
      className={`orb-wrap ${small ? 'orb-small' : ''}`}
      initial={{ opacity: 0, scale: 0.85 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
      onMouseMove={handlePointerMove}
      onMouseLeave={handlePointerLeave}
      onClick={handlePulse}
      title="Interactive 3D Neural Core — move cursor or click to pulse"
      style={{
        transform: `perspective(850px) rotateX(${tilt.rx.toFixed(1)}deg) rotateY(${tilt.ry.toFixed(1)}deg)`,
      }}
    >
      <div className="orb-volumetric-glow" aria-hidden="true" />
      <canvas ref={canvasRef} className="orb-canvas-3d" aria-hidden="true" />
      <div className="orb-ring-3d ring-a" aria-hidden="true" />
      <div className="orb-ring-3d ring-b" aria-hidden="true" />
      <div className="orb-ring-3d ring-c" aria-hidden="true" />
      <motion.div
        className="orb-core"
        animate={{ y: [0, -5, 0] }}
        transition={{ duration: 4.5, repeat: Infinity, ease: 'easeInOut' }}
      >
        <span className="orb-lens-specular" aria-hidden="true" />
        <img
          src={theme === 'dark' ? logoLight : logoDark}
          alt="DOC AI Neural Core"
          className="orb-logo-img"
        />
      </motion.div>
    </motion.div>
  )
}
