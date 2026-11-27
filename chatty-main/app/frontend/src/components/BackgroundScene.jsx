import { useEffect, useRef } from 'react'

/**
 * Full-viewport 3D Spatial Depth Scene:
 * - Interactive 3D perspective particle & neural constellation mesh on <canvas>
 * - Mouse-driven 3D camera parallax
 * - Layered CSS 3D horizon grid & volumetric color blooms
 */
export default function BackgroundScene({ theme = 'dark' }) {
  const canvasRef = useRef(null)
  const pointerRef = useRef({ x: 0, y: 0 })

  useEffect(() => {
    const onMove = e => {
      const w = window.innerWidth || 1
      const h = window.innerHeight || 1
      pointerRef.current.x = (e.clientX / w - 0.5) * 2
      pointerRef.current.y = (e.clientY / h - 0.5) * 2
    }
    window.addEventListener('pointermove', onMove, { passive: true })
    return () => window.removeEventListener('pointermove', onMove)
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let width = 0
    let height = 0
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      width = window.innerWidth
      height = window.innerHeight
      canvas.width = Math.floor(width * dpr)
      canvas.height = Math.floor(height * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }
    resize()
    window.addEventListener('resize', resize)

    // 3D depth particles distributed in a box [-1..1, -1..1, 0.1..1.6]
    const COUNT = 56
    const particles = Array.from({ length: COUNT }, (_, i) => ({
      x: ((i * 73) % 200) / 100 - 1,
      y: ((i * 137) % 200) / 100 - 1,
      z: 0.25 + ((i * 47) % 100) / 75,
      vx: (((i * 29) % 20) - 10) * 0.000045,
      vy: (((i * 53) % 20) - 10) * 0.000045,
      vz: -0.00055 - ((i % 5) * 0.00018),
      size: 1.4 + (i % 3) * 0.75,
      accent: i % 4 === 0,
    }))

    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches
    let animId = 0
    let camX = 0
    let camY = 0

    const draw = () => {
      camX += (pointerRef.current.x * 0.12 - camX) * 0.05
      camY += (pointerRef.current.y * 0.1 - camY) * 0.05

      ctx.clearRect(0, 0, width, height)
      const cx = width * 0.56
      const cy = height * 0.45
      const fov = Math.min(width, height) * 0.85

      const isDark = theme === 'dark'
      const primaryRgb = isDark ? '96, 165, 250' : '37, 99, 235'
      const cyanRgb = isDark ? '56, 189, 248' : '14, 165, 233'

      const projected = []
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i]
        if (!reducedMotion) {
          p.x += p.vx
          p.y += p.vy
          p.z += p.vz
          if (p.z < 0.18) {
            p.z = 1.55
            p.x = ((Math.sin(i * 19.3 + performance.now() * 0.001) + 1) * 0.5) * 2 - 1
            p.y = ((Math.cos(i * 11.7 + performance.now() * 0.001) + 1) * 0.5) * 2 - 1
          }
          if (p.x > 1.15 || p.x < -1.15) p.vx *= -1
          if (p.y > 1.15 || p.y < -1.15) p.vy *= -1
        }

        const scale = fov / (p.z * 520)
        const sx = cx + (p.x - camX / p.z) * width * 0.48 * scale * 0.45
        const sy = cy + (p.y - camY / p.z) * height * 0.48 * scale * 0.45
        const alpha = Math.max(0.08, Math.min(isDark ? 0.72 : 0.42, (1.6 - p.z) * (isDark ? 0.52 : 0.3)))
        projected.push({ sx, sy, z: p.z, r: p.size * Math.min(2.4, scale * 0.65), alpha, accent: p.accent })
      }

      // Synaptic 3D connections between nearby foreground nodes
      for (let i = 0; i < projected.length; i++) {
        for (let j = i + 1; j < projected.length; j++) {
          const a = projected[i]
          const b = projected[j]
          const dist = Math.hypot(a.sx - b.sx, a.sy - b.sy)
          if (dist < 145) {
            const lineAlpha = (1 - dist / 145) * (isDark ? 0.22 : 0.12)
            ctx.strokeStyle = `rgba(${primaryRgb}, ${lineAlpha.toFixed(3)})`
            ctx.lineWidth = 1
            ctx.beginPath()
            ctx.moveTo(a.sx, a.sy)
            ctx.lineTo(b.sx, b.sy)
            ctx.stroke()
          }
        }
      }

      // Draw glowing depth nodes
      for (let i = 0; i < projected.length; i++) {
        const p = projected[i]
        const rgb = p.accent ? cyanRgb : primaryRgb
        ctx.fillStyle = `rgba(${rgb}, ${p.alpha.toFixed(3)})`
        ctx.beginPath()
        ctx.arc(p.sx, p.sy, p.r, 0, Math.PI * 2)
        ctx.fill()
      }

      if (!reducedMotion) {
        animId = window.requestAnimationFrame(draw)
      }
    }

    animId = window.requestAnimationFrame(draw)
    return () => {
      window.removeEventListener('resize', resize)
      if (animId) window.cancelAnimationFrame(animId)
    }
  }, [theme])

  return (
    <div className={`spatial-backdrop spatial-${theme}`} aria-hidden="true">
      <div className="spatial-aurora aurora-one" />
      <div className="spatial-aurora aurora-two" />
      <div className="spatial-aurora aurora-three" />
      <canvas ref={canvasRef} className="spatial-particles-canvas" />
      <div className="spatial-grid-floor" />
      <div className="spatial-vignette" />
    </div>
  )
}
