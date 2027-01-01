import * as React from "react"
import katex from "katex"

export interface TexProps {
  children: string
  block?: boolean
  className?: string
}

/** 在组件内部渲染 KaTeX 数学公式。 */
export function Tex({ children, block = false, className }: TexProps) {
  const html = React.useMemo(
    () =>
      katex.renderToString(children, {
        displayMode: block,
        throwOnError: false,
        strict: "ignore",
      }),
    [children, block],
  )
  if (block) {
    return <div className={className} dangerouslySetInnerHTML={{ __html: html }} />
  }
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
}
