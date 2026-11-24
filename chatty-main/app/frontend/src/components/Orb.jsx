import { motion } from 'motion/react'
import logoLight from '../assets/logo_light.png'
import logoDark from '../assets/logo_dark.png'

export default function Orb({ small = false, theme = 'light' }) {
  return (
    <motion.div
      className={`orb-wrap ${small ? 'orb-small' : ''}`}
      initial={{ opacity: 0, scale: 0.88 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.5 }}
    >
      <motion.div
        className="orb-halo"
        animate={{ rotate: 360 }}
        transition={{ duration: 35, repeat: Infinity, ease: 'linear' }}
      />
      <motion.div
        className="orb-core"
        animate={{ y: [0, -5, 0], scale: [1, 1.02, 1] }}
        transition={{ duration: 5, repeat: Infinity, ease: 'easeInOut' }}
      >
        <img
          src={theme === 'dark' ? logoLight : logoDark}
          alt="DOC AI Neural Core"
          className="orb-logo-img"
        />
      </motion.div>
      <div className="orb-glint" />
    </motion.div>
  )
}
