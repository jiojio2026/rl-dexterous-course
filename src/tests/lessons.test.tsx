/**
 * 课程冒烟测试（参考 Ohmwork 的 lessons.test.tsx）：
 * 1. 渲染每一节已编写的 MDX 课文，核对结构（标题、Lab、Quiz、小结、KaTeX、无 NaN/Infinity）。
 * 2. 将每个实验的滑块推至两端，点遍所有开关、单选和按钮，遍历每道小题的每个选项。
 * 3. 校验 SVG 属性中不出现 NaN / undefined。
 * 4. 校验不存在游离于 curriculum.ts 之外的 MDX 文件，且第 1–3 阶段全部 18 节课均已完成。
 */
import type * as React from "react"
import { describe, expect, it } from "vitest"
import { act, cleanup, fireEvent, render } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { MDXProvider } from "@mdx-js/react"
import { LESSONS, STAGES } from "@/curriculum/curriculum"
import { mdxComponents } from "@/kit/mdx"

const modules = import.meta.glob<{ default: React.ComponentType }>("/src/content/*/*.mdx")
const lessonFile = (key: string) => `/src/content/${key}.mdx`

const BROKEN = /\bNaN\b|\bundefined\b|\[object Object\]|\bInfinity\b/

function texErrors(root: HTMLElement): string[] {
  return [...root.querySelectorAll(".katex-error")].map(
    (el) => el.getAttribute("title") ?? el.textContent ?? "katex-error",
  )
}

function badSvgAttrs(root: HTMLElement): string[] {
  const bad: string[] = []
  for (const el of root.querySelectorAll("svg *")) {
    for (const attr of el.attributes) {
      if (/NaN|undefined|Infinity/.test(attr.value)) {
        bad.push(`<${el.tagName} ${attr.name}="${attr.value}">`)
      }
    }
  }
  return bad
}

function assertClean(root: HTMLElement, context: string) {
  expect(root.textContent, `${context}: broken text`).not.toMatch(BROKEN)
  expect(texErrors(root), `${context}: KaTeX parse errors`).toEqual([])
  expect(badSvgAttrs(root), `${context}: invalid SVG attributes`).toEqual([])
}

describe("lessons", () => {
  for (const { key } of LESSONS) {
    const load = modules[lessonFile(key)]
    it.skipIf(!load)(`${key} renders and all interactive controls work`, async () => {
      const { default: Content } = await load()
      const { container } = render(
        <MemoryRouter>
          <MDXProvider components={mdxComponents}>
            <article className="lesson">
              <Content />
            </article>
          </MDXProvider>
        </MemoryRouter>,
      )

      const headings = [...container.querySelectorAll("article.lesson > h2")]
      expect(headings.length, "lesson must have at least 2 h2 sections").toBeGreaterThan(1)
      expect(headings[headings.length - 1]?.textContent?.trim(), "last h2 must be 小结").toBe("小结")
      expect(container.querySelectorAll("[data-lab]").length, "lesson must have at least 1 <Lab>").toBeGreaterThan(0)
      expect(container.querySelectorAll("[data-quiz]").length, "lesson must have at least 2 <Quiz>").toBeGreaterThanOrEqual(2)
      assertClean(container, "initial render")

      // Push every range slider inside <Lab> to both min and max
      for (const input of container.querySelectorAll<HTMLInputElement>("[data-lab] input[type=range]")) {
        for (const val of [input.min, input.max]) {
          act(() => {
            fireEvent.change(input, { target: { value: val } })
          })
          assertClean(container, `slider ${input.id} at ${val}`)
        }
      }

      // Click switches, radios, and buttons inside <Lab>
      const labControls = container.querySelectorAll<HTMLElement>(
        "[data-lab] [role=switch], [data-lab] [role=radio], [data-lab] button:not([role=combobox]), [data-lab] [role=button]",
      )
      for (const el of labControls) {
        act(() => {
          fireEvent.click(el)
        })
        assertClean(container, `click ${el.getAttribute("aria-label") ?? el.textContent ?? el.tagName}`)
      }

      // Select every option in every <Quiz>
      for (const opt of container.querySelectorAll<HTMLElement>("[data-quiz] [role=radio]")) {
        act(() => {
          fireEvent.click(opt)
        })
        assertClean(container, `quiz option ${opt.textContent}`)
      }

      cleanup()
    })
  }

  it("has no mdx content file outside the curriculum", () => {
    const known = new Set(LESSONS.map((l) => lessonFile(l.key)))
    const unknown = Object.keys(modules).filter((p) => !known.has(p))
    expect(unknown).toEqual([])
  })

  it("includes all 18 lessons for stages 1 to 3", () => {
    const requiredStageIds = new Set(["basics", "learning", "policy"])
    const required = STAGES.filter((s) => requiredStageIds.has(s.id)).flatMap((s) =>
      s.chapters.flatMap((c) => c.lessons.map((l) => `${c.id}/${l.slug}`)),
    )
    expect(required).toHaveLength(18)
    const missing = required.filter((key) => !modules[lessonFile(key)])
    expect(missing, "missing mdx files in stages 1-3").toEqual([])
  })
})
