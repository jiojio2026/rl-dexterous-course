# 开发指南

技术栈：Vite、React 19、TypeScript、Tailwind CSS v4、MDX（`remark-gfm`、`remark-math`、`rehype-katex`）、KaTeX、React Router 7、Vitest、Python 3.10+、PyTorch、Gymnasium、MuJoCo。

## 常用命令

```bash
# 前端开发与构建
npm install
npm run dev          # http://localhost:5280
npm run typecheck    # tsc --noEmit
npm test             # vitest run（课程冒烟、目录校验、数学模型、设计守卫）
npm run build        # 类型检查 + 打包到 dist/
npm run preview      # 本地预览 dist/

# Python 测试与脚本运行
cd python
python3 -m pytest -q
python3 -m lessons.pg.ppo --env CartPole-v1
python3 -m lessons.pg.ppo --env CartPole-v1 --quick   # 快速冒烟
```

单章定向测试（开发某章时推荐）：

```bash
npx vitest run src/tests/lessons.test.tsx -t "pg/"
npx vitest run src/tests/models-pg.test.ts src/tests/design-guard.test.ts
cd python && python3 -m pytest -q tests/test_pg.py
```

## 目录结构

```text
rl_leason/
  docs/
    OHMWORK_REVIEW.md      Ohmwork 设计模式复盘与取舍说明
    AUTHORING.md           课程正文、交互组件与 Python 脚本编写规范
    DESIGN.md              CSS token、明暗主题与学科数据颜色语义
    DEVELOPMENT.md         本文件
  src/
    main.tsx               挂载 Router、KaTeX 样式与全局 token
    App.tsx                课程配置注入（CourseProvider）与路由表
    index.css              全部颜色 token、.lesson 排版、.lab-range 滑块
    curriculum/
      curriculum.ts        单一事实来源：6 阶段、32 节课元数据与查询工具
    kit/                   通用教学套件（不含 RL 领域逻辑，替代 jim-learn/kit）
      index.ts  mdx.tsx
      shell/               Shell、HomePage、ChapterPage、LessonPage、NotFound、progress
      lab/                 Lab、controls、Plot、Tex、Quiz、callouts、hooks、format、math
    lab/                   RL 学科专用工具：颜色语义、GridWorld、bandit/gridworld 模型
    content/<章>/<slug>.mdx
    widgets/<章>/<Name>Lab.tsx & model.ts
    tests/                 setup、curriculum、design-guard、lessons、models-*.test.ts
  python/
    requirements.txt  pytest.ini  conftest.py  README.md
    rlcourse/              plotting、gridworld、bandit 及各章共用辅助模块
    lessons/<章>/<slug>.py 单文件可运行课程脚本
    tests/test_<章>.py     算法性质断言与 --quick 冒烟测试
```

## 如何新增或补全一节课

1. **确认目录登记**：所有 32 节课已在 `src/curriculum/curriculum.ts` 登记；若新增章节或课时，先更新 `STAGES`，确保 `slug` 全局唯一。
2. **编写模型与组件**：把纯数学计算放进 `src/widgets/<章>/model.ts`，在 `src/widgets/<章>/<Name>Lab.tsx` 中用 `@/lab` 零件搭建 `<Lab>`，遵守 `docs/AUTHORING.md` 的性能与边界安全约束。
3. **编写课文**：新建 `src/content/<章>/<slug>.mdx`（不写一级标题和 frontmatter，至少 1 个 `<Lab>`、2 个 `<Quiz>`，以 `## 小结` 收尾）。`App.tsx` 通过 `import.meta.glob` 自动发现，无需手动改路由。
4. **编写配套 Python 脚本**：新建 `python/lessons/<章>/<slug_下划线>.py`，提供 `main(argv=None)` 并支持 `--quick --seed --out`，在 `python/tests/test_<章>.py` 加入断言和 `--quick` 冒烟。
5. **运行验收**：确保 `npx tsc --noEmit`、`npm test`、`npm run build` 和 `cd python && python3 -m pytest -q` 全部通过。
