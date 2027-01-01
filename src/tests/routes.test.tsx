import { describe, expect, it } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { App } from "@/App"

describe("routes", () => {
  it("renders home page, chapter page, and unwritten lesson placeholder", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByText("一只机器手，怎样自己学会抓东西？")).toBeTruthy()
    cleanup()

    render(
      <MemoryRouter initialEntries={["/learn/intro"]}>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByRole("heading", { name: "问题与术语" })).toBeTruthy()
    cleanup()

    render(
      <MemoryRouter initialEntries={["/learn/grasp/grasp-env"]}>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByText("这一课还在写")).toBeTruthy()
    cleanup()
  })
})
