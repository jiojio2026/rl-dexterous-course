import * as React from "react"
import { CheckCircle2, XCircle } from "lucide-react"

export interface QuizProps {
  question: string
  options: string[]
  answer: number
  explain: string
}

const LETTERS = ["A", "B", "C", "D", "E", "F"]

export function Quiz({ question, options, answer, explain }: QuizProps) {
  const [picked, setPicked] = React.useState<number | null>(null)
  const isRight = picked === answer

  return (
    <div
      data-quiz
      role="radiogroup"
      aria-label={question}
      className="my-6 rounded-lg border bg-sunken p-4"
    >
      <div className="mb-3 flex items-baseline gap-2">
        <span className="rounded bg-muted px-1.5 py-0.5 text-xs font-medium text-muted-foreground">随堂小题</span>
        <p className="m-0 text-sm font-medium text-foreground">{question}</p>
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
              onClick={() => setPicked(idx)}
              className="flex items-start gap-2.5 rounded-md border px-3 py-2 text-left text-sm transition-colors hover:bg-muted"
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
          className="mt-3 rounded-md border px-3 py-2 text-sm leading-relaxed"
          style={{
            backgroundColor: isRight ? "var(--surface-good)" : "var(--surface-warn)",
            borderColor: isRight ? "var(--border-good)" : "var(--border-warn)",
          }}
        >
          {isRight ? (
            <>
              <strong style={{ color: "var(--c-good)" }}>答对了。</strong>
              <span>{explain}</span>
            </>
          ) : (
            <span>再想一想，或对照上面的公式与实验再试一次。</span>
          )}
        </div>
      )}
    </div>
  )
}
