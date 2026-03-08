"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { CheckCircle2, Circle, Package, Flag, Settings, Search, Lightbulb, Brain } from "lucide-react"
import { cn } from "@/lib/utils"

type TimelineStatus = "success" | "partial" | "fail" | "pending" | "action"

interface TimelineEntry {
  title: string
  description: string
  time: string
  status: string
  icon?: string
}

interface ExperimentTimelineProps {
  entries: TimelineEntry[]
}

const statusStyles: Record<string, { dot: string; line: string }> = {
  success: { dot: "bg-success", line: "bg-success/30" },
  partial: { dot: "bg-warning", line: "bg-warning/30" },
  fail: { dot: "bg-destructive", line: "bg-destructive/30" },
  pending: { dot: "bg-muted-foreground", line: "bg-muted" },
  action: { dot: "bg-primary", line: "bg-primary/30" },
}

const iconMap: Record<string, typeof CheckCircle2> = {
  setup: Settings,
  run: CheckCircle2,
  order: Package,
  finish: Flag,
  research: Search,
  hypothesis: Lightbulb,
  learn: Brain,
}

export function ExperimentTimeline({ entries }: ExperimentTimelineProps) {
  return (
    <Card className="border-border/50 h-full flex flex-col">
      <CardHeader className="pb-4">
        <CardTitle className="text-base">Experiment Timeline</CardTitle>
      </CardHeader>
      <CardContent className="flex-1 overflow-auto">
        {entries.length === 0 ? (
          <div className="h-full flex items-center justify-center text-muted-foreground text-sm">
            Run an experiment to see the timeline
          </div>
        ) : (
          <div className="relative space-y-0">
            {entries.map((entry, index) => {
              const Icon = iconMap[entry.icon || "run"] || Circle
              const isLast = index === entries.length - 1
              const styles = statusStyles[entry.status] || statusStyles.pending

              return (
                <div
                  key={index}
                  className="relative flex gap-4 pb-8 last:pb-0 animate-in fade-in slide-in-from-left-2 duration-500"
                  style={{ animationDelay: `${index * 100}ms` }}
                >
                  {!isLast && (
                    <div
                      className={cn(
                        "absolute left-[15px] top-8 w-0.5 h-[calc(100%-32px)]",
                        styles.line
                      )}
                    />
                  )}

                  <div
                    className={cn(
                      "relative z-10 flex h-8 w-8 shrink-0 items-center justify-center rounded-full",
                      styles.dot
                    )}
                  >
                    <Icon className="h-4 w-4 text-white" />
                  </div>

                  <div className="flex-1 pt-1">
                    <div className="flex items-center justify-between">
                      <h4 className="font-medium text-sm">{entry.title}</h4>
                      <span className="text-xs font-mono text-muted-foreground">
                        {entry.time}
                      </span>
                    </div>
                    <p className="text-sm text-muted-foreground mt-0.5">
                      {entry.description}
                    </p>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
