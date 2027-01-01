import * as React from "react"
import { useParams } from "react-router"
import { CheckCircle2, MessageSquarePlus, XCircle } from "lucide-react"
import { requestNoteDraft } from "../shell/notes"

export interface QuizProps {
  question: string
  options: string[]
  answer: number
  explain: string
}

const LETTERS = ["A", "B", "C", "D", "E", "F"]

export function Quiz({ question, options, answer, explain }: QuizProps) {
  const { chapter, slug } = useParams()
  const [picked, setPicked] = React.useState<number | null>(null)
  const [noted, setNoted] = React.useState(false)
  const isRight = picked === answer

  const handleRecord = () => {
    const lessonKey = chapter && slug ? `${chapter}/${slug}` : "general"
    const pickedText = picked !== null ? options[picked] : undefined
    requestNoteDraft({
      lessonKey,
      question: `小题复盘：${question}`,
      quote: pickedText && !isRight ? `当时误选了「${pickedText}」` : undefined,
    })
    setNoted(true)
  }

  return (
    <div
      data-quiz
      role="radiogroup"
      aria-label={question}
      className="my-6 rounded-xl border bg-sunken p-5"
    >
      <div className="mb-3 flex items-baseline gap-2">
        <span className="rounded bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">随堂小题</span>
        <p className="m-0 text-sm font-medium leading-relaxed text-foreground">{question}</p>
      </div>
      <div className="flex flex-col gap-2">
        {options.map((opt, idx) => {
          const selected = picked === idx
          const showGood = selected && idx === answer
          const showBad = selected && idx !== answer
          return (
            <button
              key={idx}
              type="button"
              role="radio"
              aria-checked={selected}
              onClick={() => {
                setPicked(idx)
                setNoted(false)
              }}
              className="flex items-start gap-2.5 rounded-lg border px-3 py-2.5 text-left text-sm transition-colors hover:bg-muted"
              style={{
                backgroundColor: showGood
                  ? "var(--surface-good)"
                  : showBad
                    ? "var(--surface-bad)"
                    : "var(--bg)",
                borderColor: showGood
                  ? "var(--border-good)"
                  : showBad
                    ? "var(--border-bad)"
                    : selected
                      ? "var(--accent)"
                      : "var(--border-c)",
              }}
            >
              <span className="mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-xs font-medium text-muted-foreground">
                {LETTERS[idx] ?? idx + 1}
              </span>
              <span className="flex-1 text-foreground">{opt}</span>
              {showGood && <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--c-good)" }} />}
              {showBad && <XCircle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--c-loss)" }} />}
            </button>
          )
        })}
      </div>
      {picked !== null && (
        <div
          className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2.5 text-sm leading-relaxed"
          style={{
            backgroundColor: isRight ? "var(--surface-good)" : "var(--surface-warn)",
            borderColor: isRight ? "var(--border-good)" : "var(--border-warn)",
          }}
        >
          <div className="min-w-0 flex-1">
            {isRight ? (
              <>
                <strong style={{ color: "var(--c-good)" }}>答对了。</strong>
                <span>{explain}</span>
              </>
            ) : (
              <span>再想一想，或对照上面的公式与实验再试一次。</span>
            )}
          </div>
          <button
            type="button"
            onClick={handleRecord}
            className="inline-flex shrink-0 items-center gap-1 rounded-md border bg-background px-2.5 py-1 text-xs font-medium text-foreground transition-colors hover:bg-muted"
          >
            <MessageSquarePlus className="h-3.5 w-3.5 text-muted-foreground" />
            <span>{noted ? "已带入问题栏" : "记入问题栏"}</span>
          </button>
        </div>
      )}
    </div>
  )
}
