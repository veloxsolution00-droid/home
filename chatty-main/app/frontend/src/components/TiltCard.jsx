import { useRef, useState } from 'react'

/**
 * Interactive 3D perspective card with pointer-tracked tilt and specular glare.
 */
export default function TiltCard({
  children,
  className = '',
  maxTilt = 6,
  glare = true,
  onClick,
  as: Tag = 'div',
  ...props
}) {
  const ref = useRef(null)
  const [transform, setTransform] = useState(
    'perspective(900px) rotateX(0deg) rotateY(0deg) scale3d(1, 1, 1)'
  )
  const [glarePos, setGlarePos] = useState({ x: 50, y: 50, opacity: 0 })

  const handleMove = e => {
    const el = ref.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (!rect.width || !rect.height) return
    const px = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width))
    const py = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height))
    const rotY = (px - 0.5) * maxTilt * 2
    const rotX = (0.5 - py) * maxTilt * 2
    setTransform(
      `perspective(900px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) scale3d(1.015, 1.015, 1.015)`
    )
    if (glare) {
      setGlarePos({ x: px * 100, y: py * 100, opacity: 1 })
    }
  }

  const handleLeave = () => {
    setTransform('perspective(900px) rotateX(0deg) rotateY(0deg) scale3d(1, 1, 1)')
    if (glare) {
      setGlarePos(prev => ({ ...prev, opacity: 0 }))
    }
  }

  return (
    <Tag
      ref={ref}
      className={`tilt-card-3d ${className}`}
      onMouseMove={handleMove}
      onMouseLeave={handleLeave}
      onClick={onClick}
      style={{ transform }}
      {...props}
    >
      {glare && (
        <span
          className="tilt-glare-layer"
          aria-hidden="true"
          style={{
            opacity: glarePos.opacity,
            background: `radial-gradient(240px circle at ${glarePos.x}% ${glarePos.y}%, rgba(255,255,255,0.22), rgba(59,130,246,0.08) 45%, transparent 75%)`,
          }}
        />
      )}
      {children}
    </Tag>
  )
}
