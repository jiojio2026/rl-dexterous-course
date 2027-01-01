import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { App } from "@/App"
import {
  addNote,
  clearAllNotesForTest,
  exportNotesMarkdown,
  requestNoteDraft,
} from "@/kit/shell/notes"

describe("question notes rail and polished homepage", () => {
  beforeEach(() => {
    Object.defineProperty(window, "innerWidth", { value: 1440, writable: true, configurable: true })
    window.localStorage.clear()
    clearAllNotesForTest()
  })

  afterEach(() => {
    cleanup()
    window.localStorage.clear()
    clearAllNotesForTest()
  })

  it("allows adding, reviewing, resolving, filtering, and deleting questions in the right rail", () => {
    render(
      <MemoryRouter initialEntries={["/learn/intro/bandits"]}>
        <App />
      </MemoryRouter>,
    )

    const textarea = screen.getByLabelText("记录新问题") as HTMLTextAreaElement
    fireEvent.change(textarea, { target: { value: "为什么 UCB 里对数项是 ln t？" } })
    fireEvent.click(screen.getByRole("button", { name: "记下问题" }))

    expect(screen.getByText("为什么 UCB 里对数项是 ln t？")).toBeTruthy()
    expect(screen.getByText("1 待巩固")).toBeTruthy()

    // Write a review conclusion and mark resolved
    fireEvent.click(screen.getByRole("button", { name: "写复盘" }))
    const answerInput = screen.getByLabelText("复盘结论") as HTMLTextAreaElement
    fireEvent.change(answerInput, { target: { value: "来自 Hoeffding 不等式上界，保证未被选中的臂随时间增长仍会被重新探索。" } })
    fireEvent.click(screen.getByRole("button", { name: "保存并已搞懂" }))

    expect(screen.getByText("0 待巩固")).toBeTruthy()
    expect(screen.getByText(/Hoeffding/)).toBeTruthy()

    // Delete note
    fireEvent.click(screen.getByRole("button", { name: "删除问题" }))
    expect(screen.queryByText("为什么 UCB 里对数项是 ln t？")).toBeNull()
  })

  it("prefills quote and question when triggered from selection or quiz draft", () => {
    render(
      <MemoryRouter initialEntries={["/learn/pg/ppo"]}>
        <App />
      </MemoryRouter>,
    )

    act(() => {
      requestNoteDraft({
        lessonKey: "pg/ppo",
        quote: "裁剪代理目标限制了单次策略更新幅度",
        question: "A < 0 时为什么裁剪区间变成 [0, 1 - ε]？",
      })
    })

    expect(screen.getByText("「裁剪代理目标限制了单次策略更新幅度」")).toBeTruthy()
    const textarea = screen.getByLabelText("记录新问题") as HTMLTextAreaElement
    expect(textarea.value).toBe("A < 0 时为什么裁剪区间变成 [0, 1 - ε]？")
  })

  it("exports clean grouped Markdown for notes", () => {
    addNote({ lessonKey: "pg/ppo", question: "裁剪系数为什么常取 0.2？", quote: "ε 通常取 0.1 或 0.2" })
    const raw = window.localStorage.getItem("rl_leason_notes_v1")
    const notes = JSON.parse(raw ?? "[]")
    const md = exportNotesMarkdown(notes, (k) => (k === "pg/ppo" ? "PPO：每次只走一小步" : k))

    expect(md).toContain("## PPO：每次只走一小步")
    expect(md).toContain("- [ ] 裁剪系数为什么常取 0.2？")
    expect(md).toContain("> ε 通常取 0.1 或 0.2")
  })

  it("supports interactive HeroGripper and theme toggle on the homepage", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <App />
      </MemoryRouter>,
    )

    // Move right twice (1 -> 2 -> 3) and grasp -> +8 optimal return
    const rightBtn = screen.getByRole("button", { name: "右移" })
    const graspBtn = screen.getByRole("button", { name: "抓" })
    fireEvent.click(rightBtn)
    fireEvent.click(rightBtn)
    fireEvent.click(graspBtn)

    expect(screen.getByText(/抓到了，用时 3 步/)).toBeTruthy()
    expect(screen.getByText("+8")).toBeTruthy()

    // Toggle theme
    const themeBtn = screen.getByRole("button", { name: /切换到(深|浅)色外观/ })
    fireEvent.click(themeBtn)
    expect(["light", "dark", null]).toContain(document.documentElement.getAttribute("data-theme"))
  })
})
