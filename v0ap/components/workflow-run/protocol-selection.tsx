"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { Bot, Hand, Search, Sparkles } from "lucide-react"

type PresetStatus = "untried" | "success" | "partial" | "fail"

interface PresetInfo {
  id: string
  status: string
  label?: string
  temp?: number
  cycles?: number
  ratio?: string
  coating_hr?: number
  block?: string
}

interface ProtocolSelectionProps {
  presets: PresetInfo[]
  isRunning: boolean
  onRunAI: () => void
  onRunNaive: () => void
  onRunResearch?: () => void
  onRunResearchGenerate?: () => void
}

const statusStyles: Record<string, string> = {
  untried: "bg-muted/50 border-border/50",
  success: "bg-success/10 border-success/30",
  partial: "bg-warning/10 border-warning/30",
  fail: "bg-destructive/10 border-destructive/30",
}

const defaultPresets: PresetInfo[] = [
  { id: "0", temp: 55, cycles: 25, ratio: "conservative", status: "untried", label: "55°C / 25 cyc / conservative" },
  { id: "1", temp: 55, cycles: 25, ratio: "aggressive", status: "untried", label: "55°C / 25 cyc / aggressive" },
  { id: "2", temp: 55, cycles: 35, ratio: "conservative", status: "untried", label: "55°C / 35 cyc / conservative" },
  { id: "3", temp: 55, cycles: 35, ratio: "aggressive", status: "untried", label: "55°C / 35 cyc / aggressive" },
  { id: "4", temp: 65, cycles: 25, ratio: "conservative", status: "untried", label: "65°C / 25 cyc / conservative" },
  { id: "5", temp: 65, cycles: 25, ratio: "aggressive", status: "untried", label: "65°C / 25 cyc / aggressive" },
  { id: "6", temp: 65, cycles: 35, ratio: "conservative", status: "untried", label: "65°C / 35 cyc / conservative" },
  { id: "7", temp: 65, cycles: 35, ratio: "aggressive", status: "untried", label: "65°C / 35 cyc / aggressive" },
  { id: "8", temp: 72, cycles: 25, ratio: "conservative", status: "untried", label: "72°C / 25 cyc / conservative" },
  { id: "9", temp: 72, cycles: 25, ratio: "aggressive", status: "untried", label: "72°C / 25 cyc / aggressive" },
  { id: "10", temp: 72, cycles: 35, ratio: "conservative", status: "untried", label: "72°C / 35 cyc / conservative" },
  { id: "11", temp: 72, cycles: 35, ratio: "aggressive", status: "untried", label: "72°C / 35 cyc / aggressive" },
]

export function ProtocolSelection({
  presets,
  isRunning,
  onRunAI,
  onRunNaive,
  onRunResearch,
  onRunResearchGenerate,
}: ProtocolSelectionProps) {
  const displayPresets = presets.length > 0 ? presets : defaultPresets

  return (
    <Card className="border-border/50 h-full flex flex-col">
      <CardHeader className="pb-4">
        <CardTitle className="text-base">Protocol Selection</CardTitle>
      </CardHeader>
      <CardContent className="flex-1 flex flex-col">
        <div className="grid grid-cols-3 gap-2 flex-1">
          {displayPresets.map((preset) => (
            <div
              key={preset.id}
              className={cn(
                "relative rounded-lg border p-2 text-left transition-all duration-200",
                statusStyles[preset.status] ?? statusStyles.untried
              )}
            >
              <div className="font-mono text-xs space-y-0.5">
                {preset.label ? (
                  <div className="font-medium text-[11px] leading-tight break-words">{preset.label}</div>
                ) : (
                  <>
                    <div className="font-medium">{preset.temp ?? "—"}°C</div>
                    <div className="text-muted-foreground">{preset.cycles ?? "—"} cyc</div>
                    <div className="text-muted-foreground">{(preset.ratio ?? "").slice(0, 5)}</div>
                  </>
                )}
              </div>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap gap-3 mt-4 pt-4 border-t border-border/50">
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <div className="h-2 w-2 rounded-full bg-success" />
            <span>Success</span>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <div className="h-2 w-2 rounded-full bg-warning" />
            <span>Partial</span>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <div className="h-2 w-2 rounded-full bg-destructive" />
            <span>Fail</span>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <div className="h-2 w-2 rounded-full bg-muted-foreground" />
            <span>Untried</span>
          </div>
        </div>

        <div className="space-y-2 mt-4 pt-4 border-t border-border/50">
          <Button className="w-full" size="sm" onClick={onRunAI} disabled={isRunning}>
            <Bot className="h-4 w-4 mr-2" />
            {isRunning ? "Running..." : "Run with AI Agent"}
          </Button>
          {onRunResearch && (
            <Button variant="default" className="w-full bg-primary/90" size="sm" onClick={onRunResearch} disabled={isRunning}>
              <Search className="h-4 w-4 mr-2" />
              Run Research Agent
            </Button>
          )}
          {onRunResearchGenerate && (
            <Button variant="default" className="w-full bg-primary" size="sm" onClick={onRunResearchGenerate} disabled={isRunning}>
              <Sparkles className="h-4 w-4 mr-2" />
              Research & Generate (any protocol)
            </Button>
          )}
          <Button variant="secondary" className="w-full" size="sm" onClick={onRunNaive} disabled={isRunning}>
            <Hand className="h-4 w-4 mr-2" />
            Run Naive Baseline
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
