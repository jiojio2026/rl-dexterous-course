import * as React from "react"
import type { Chapter, LessonRef, Stage } from "@/curriculum/curriculum"

export type LessonModuleMap = Record<string, () => Promise<{ default: React.ComponentType }>>

export interface CourseConfig {
  name: string
  subtitle: string
  heroQuestion: string
  heroIntro: string
  heroVisual?: React.ReactNode
  stages: Stage[]
  chapters: Chapter[]
  lessons: LessonRef[]
  modules: LessonModuleMap
  lessonModuleKey: (lessonKey: string) => string
}

const CourseContext = React.createContext<CourseConfig | null>(null)

export function CourseProvider({
  config,
  children,
}: {
  config: CourseConfig
  children: React.ReactNode
}) {
  return <CourseContext.Provider value={config}>{children}</CourseContext.Provider>
}

export function useCourse(): CourseConfig {
  const ctx = React.useContext(CourseContext)
  if (!ctx) throw new Error("useCourse must be used inside CourseProvider")
  return ctx
}

export function isLessonWritten(config: CourseConfig, lessonKey: string): boolean {
  return Boolean(config.modules[config.lessonModuleKey(lessonKey)])
}
