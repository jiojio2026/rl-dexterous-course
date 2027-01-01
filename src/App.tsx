import type * as React from "react"
import { Route, Routes } from "react-router"
import { CHAPTERS, LESSONS, STAGES } from "@/curriculum/curriculum"
import {
  ChapterPage,
  CourseProvider,
  HomePage,
  LessonPage,
  NotFound,
  Shell,
  type CourseConfig,
  type LessonModuleMap,
} from "@/kit"
import { HeroGripper } from "@/site/HeroGripper"

const modules = import.meta.glob("/src/content/*/*.mdx") as LessonModuleMap

const COURSE_CONFIG: CourseConfig = {
  name: "RL · 灵巧手抓握课",
  subtitle: "交互式强化学习课程",
  heroQuestion: "一只机器手，怎样自己学会抓东西？",
  heroIntro:
    "写死二十多个关节的轨迹几乎不可能，但只要给它一套评分规则和足够多的试错机会，强化学习能自己摸索出抓握策略。从多臂老虎机与贝尔曼方程出发，一路推到连续动作 PPO，再走向 MuJoCo 灵巧手抓握与真机部署。",
  heroVisual: <HeroGripper />,
  stages: STAGES,
  chapters: CHAPTERS,
  lessons: LESSONS,
  modules,
  lessonModuleKey: (key) => `/src/content/${key}.mdx`,
}

export function App() {
  return (
    <CourseProvider config={COURSE_CONFIG}>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<HomePage />} />
          <Route path="/learn/:chapter" element={<ChapterPage />} />
          <Route path="/learn/:chapter/:slug" element={<LessonPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </CourseProvider>
  )
}
