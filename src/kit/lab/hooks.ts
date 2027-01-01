import * as React from "react"

export interface Playback {
  playing: boolean
  toggle: () => void
  setPlaying: React.Dispatch<React.SetStateAction<boolean>>
}

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches
}

export function usePlayback(initial = false): Playback {
  const [playing, setPlaying] = React.useState(() => (prefersReducedMotion() ? false : initial))
  const toggle = React.useCallback(() => setPlaying((p) => !p), [])
  return { playing, toggle, setPlaying }
}

export function useSeed(initial = 42): [number, () => void] {
  const [seed, setSeed] = React.useState(initial)
  const reseed = React.useCallback(() => {
    setSeed((s) => ((s * 1664525 + 1013904223) >>> 0) % 100000)
  }, [])
  return [seed, reseed]
}

export function useVisible(ref: React.RefObject<Element | null>): boolean {
  const [visible, setVisible] = React.useState(false)
  React.useEffect(() => {
    const el = ref.current
    if (!el || typeof IntersectionObserver === "undefined") {
      setVisible(false)
      return
    }
    const obs = new IntersectionObserver(
      (entries) => {
        setVisible(entries.some((e) => e.isIntersecting))
      },
      { threshold: 0.05 },
    )
    obs.observe(el)
    return () => obs.disconnect()
  }, [ref])
  return visible
}

/** 仅在元素可见且 active 为真时逐帧触发回调；在测试环境（空 IntersectionObserver）下不会运行。 */
export function useFrame(
  cb: (dt: number) => void,
  active: boolean,
  ref?: React.RefObject<Element | null>,
): void {
  const cbRef = React.useRef(cb)
  cbRef.current = cb
  const fallbackRef = React.useRef<Element | null>(null)
  const targetRef = ref ?? fallbackRef
  const visible = useVisible(targetRef)

  React.useEffect(() => {
    if (!active || !visible || typeof requestAnimationFrame === "undefined") return
    let raf = 0
    let last = performance.now()
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      cbRef.current(dt)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [active, visible])
}

/** 仅在元素可见且 running 为真时推进秒表时间（单位：秒）。 */
export function useTime(running: boolean, ref?: React.RefObject<Element | null>): number {
  const [t, setT] = React.useState(0)
  useFrame((dt) => setT((prev) => prev + dt), running, ref)
  return t
}
