import fs from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"

const SRC_ROOT = path.resolve(import.meta.dirname, "..")
const TARGET_DIRS = ["widgets", "content", "lab", "kit", "site"]
const CODE_EXTS = new Set([".ts", ".tsx", ".mdx"])
const RAW_COLOR_RE = /#[0-9a-f]{3,8}\b|\b(?:rgb|rgba|hsl|hsla)\s*\(/gi

function walk(dir: string): string[] {
  if (!fs.existsSync(dir)) return []
  const out: string[] = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      out.push(...walk(full))
    } else if (CODE_EXTS.has(path.extname(entry.name))) {
      out.push(full)
    }
  }
  return out
}

describe("design guard", () => {
  it("forbids hardcoded hex, rgb(), or hsl() color literals outside src/index.css", () => {
    const violations: string[] = []
    for (const rel of TARGET_DIRS) {
      for (const file of walk(path.join(SRC_ROOT, rel))) {
        const text = fs.readFileSync(file, "utf8")
        const lines = text.split("\n")
        lines.forEach((line, idx) => {
          const matches = line.match(RAW_COLOR_RE)
          if (matches) {
            const shortPath = path.relative(SRC_ROOT, file)
            violations.push(`${shortPath}:${idx + 1} -> ${matches.join(", ")}`)
          }
        })
      }
    }
    expect(violations, "hardcoded color literals found; use CSS vars / trace.* instead").toEqual([])
  })
})
