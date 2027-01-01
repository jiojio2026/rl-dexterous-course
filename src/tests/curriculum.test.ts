import { describe, expect, it } from "vitest"
import { CHAPTERS, LESSONS, STAGES, findChapter, findLesson, prevNext } from "@/curriculum/curriculum"

describe("curriculum", () => {
  it("registers 6 stages and 32 lessons with unique slugs and valid keys", () => {
    expect(STAGES).toHaveLength(6)
    expect(LESSONS).toHaveLength(32)

    const slugs = new Set<string>()
    const keys = new Set<string>()
    const chapterIds = new Set<string>()

    for (const ch of CHAPTERS) {
      expect(ch.id).toMatch(/^[a-z0-9-]+$/)
      expect(chapterIds.has(ch.id)).toBe(false)
      chapterIds.add(ch.id)
      expect(findChapter(ch.id)).toBe(ch)
    }

    for (const lesson of LESSONS) {
      expect(lesson.slug).toMatch(/^[a-z0-9-]+$/)
      expect(lesson.key).toBe(`${lesson.chapter.id}/${lesson.slug}`)
      expect(slugs.has(lesson.slug)).toBe(false)
      expect(keys.has(lesson.key)).toBe(false)
      slugs.add(lesson.slug)
      keys.add(lesson.key)
      expect(lesson.minutes).toBeGreaterThanOrEqual(10)
      expect(lesson.minutes).toBeLessThanOrEqual(20)
      expect(findLesson(lesson.key)).toBe(lesson)
    }

    expect(prevNext(LESSONS[0].key).prev).toBeUndefined()
    expect(prevNext(LESSONS[0].key).next).toBe(LESSONS[1])
    expect(prevNext(LESSONS[LESSONS.length - 1].key).next).toBeUndefined()
  })
})
