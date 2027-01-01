import fs from "node:fs"
import path from "node:path"
import { defineConfig } from "vitest/config"
import type { Plugin } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"
import mdx from "@mdx-js/rollup"
import remarkGfm from "remark-gfm"
import remarkMath from "remark-math"
import rehypeKatex from "rehype-katex"
import { CHAPTERS, LESSONS } from "./src/curriculum/curriculum.ts"

/**
 * 静态部署路由入口生成（适配 GitHub Pages）：
 * 为所有章节页、课程页生成对应的 index.html（深层链接直接刷新返回 200），
 * 同时生成 404.html 与 .nojekyll。
 */
function staticRouteEntries(): Plugin {
  let outDir = "dist"
  return {
    name: "static-route-entries",
    apply: "build",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir)
    },
    closeBundle() {
      const indexPath = path.join(outDir, "index.html")
      if (!fs.existsSync(indexPath)) return
      const template = fs.readFileSync(indexPath, "utf8")
      const withTitle = (title: string) =>
        template.replace(/<title>.*?<\/title>/, `<title>${title} · 强化学习与灵巧手抓握</title>`)

      for (const ch of CHAPTERS) {
        const dir = path.join(outDir, "learn", ch.id)
        fs.mkdirSync(dir, { recursive: true })
        fs.writeFileSync(path.join(dir, "index.html"), withTitle(ch.title))
      }

      for (const lesson of LESSONS) {
        const dir = path.join(outDir, "learn", lesson.chapter.id, lesson.slug)
        fs.mkdirSync(dir, { recursive: true })
        fs.writeFileSync(path.join(dir, "index.html"), withTitle(lesson.title))
      }

      fs.writeFileSync(path.join(outDir, "404.html"), template)
      fs.writeFileSync(path.join(outDir, ".nojekyll"), "")
    },
  }
}

export default defineConfig({
  base: process.env.VITE_BASE ?? "/",
  plugins: [
    {
      enforce: "pre",
      ...mdx({
        remarkPlugins: [remarkGfm, remarkMath],
        rehypePlugins: [rehypeKatex],
        providerImportSource: "@mdx-js/react",
      }),
    },
    react(),
    tailwindcss(),
    staticRouteEntries(),
  ],
  resolve: {
    alias: {
      "@": path.resolve(import.meta.dirname, "src"),
    },
  },
  server: {
    port: 5280,
    watch: {
      ignored: ["**/python/**", "**/dist/**"],
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["src/tests/setup.ts"],
    css: false,
    testTimeout: 30000,
  },
})
