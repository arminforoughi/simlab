"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"

interface EnvState {
  elapsed_minutes: number
  remaining_budget: number
  inventory: Record<string, number>
  best_result: string
  max_time: number
  max_budget: number
}

interface EnvironmentStateProps {
  data: EnvState | null
}

const resultBadgeStyles: Record<string, string> = {
  success: "bg-success/10 text-success border-success/20",
  partial: "bg-warning/10 text-warning border-warning/20",
  fail: "bg-destructive/10 text-destructive border-destructive/20",
  none: "bg-muted/50 text-muted-foreground border-muted",
}

const inventoryColors: Record<string, string> = {
  tips: "bg-primary",
  buffer: "bg-chart-2",
  polymerase: "bg-warning",
  samples: "bg-chart-5",
}

const inventoryMax: Record<string, number> = {
  tips: 20,
  buffer: 20,
  polymerase: 20,
  samples: 20,
}

export function EnvironmentState({ data }: EnvironmentStateProps) {
  const elapsed = data?.elapsed_minutes ?? 0
  const maxTime = data?.max_time ?? 240
  const budget = data?.remaining_budget ?? 500
  const maxBudget = data?.max_budget ?? 500
  const inventory = data?.inventory ?? { tips: 10, buffer: 10, polymerase: 5, samples: 8 }
  const bestResult = data?.best_result ?? "none"

  const timePercentage = (elapsed / maxTime) * 100
  const budgetPercentage = (budget / maxBudget) * 100

  return (
    <Card className="border-border/50 h-full flex flex-col">
      <CardHeader className="pb-4">
        <CardTitle className="text-base">Environment State</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6 flex-1">
        <div className="grid grid-cols-2 gap-4">
          <CircularProgress
            label="Elapsed Time"
            value={Math.round(elapsed)}
            max={maxTime}
            unit="min"
            percentage={timePercentage}
            color="stroke-primary"
          />
          <CircularProgress
            label="Budget Left"
            value={Math.round(budget)}
            max={maxBudget}
            unit="$"
            percentage={budgetPercentage}
            color="stroke-success"
            prefix="$"
          />
        </div>

        <div className="space-y-4">
          <h4 className="text-sm font-medium text-muted-foreground">Inventory</h4>
          {Object.entries(inventory).map(([name, current]) => {
            const max = inventoryMax[name] ?? 20
            return (
              <div key={name} className="space-y-1.5">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-muted-foreground capitalize">{name}</span>
                  <span className="font-mono text-xs">
                    {current}/{max}
                  </span>
                </div>
                <div className="h-2 bg-muted rounded-full overflow-hidden">
                  <div
                    className={`h-full ${inventoryColors[name] ?? "bg-primary"} rounded-full transition-all duration-500`}
                    style={{ width: `${(current / max) * 100}%` }}
                  />
                </div>
              </div>
            )
          })}
        </div>

        <div className="pt-4 border-t border-border/50">
          <h4 className="text-sm font-medium text-muted-foreground mb-3">Current Best Result</h4>
          <Badge
            variant="outline"
            className={`${resultBadgeStyles[bestResult] ?? resultBadgeStyles.none} text-lg px-4 py-2`}
          >
            {bestResult === "none" ? "Waiting..." : bestResult.charAt(0).toUpperCase() + bestResult.slice(1)}
          </Badge>
        </div>
      </CardContent>
    </Card>
  )
}

function CircularProgress({
  label,
  value,
  max,
  unit,
  percentage,
  color,
  prefix = "",
}: {
  label: string
  value: number
  max: number
  unit: string
  percentage: number
  color: string
  prefix?: string
}) {
  const radius = 40
  const circumference = 2 * Math.PI * radius
  const strokeDashoffset = circumference - (percentage / 100) * circumference

  return (
    <div className="flex flex-col items-center">
      <div className="relative w-24 h-24">
        <svg className="w-full h-full -rotate-90" viewBox="0 0 100 100">
          <circle cx="50" cy="50" r={radius} className="stroke-muted fill-none" strokeWidth="8" />
          <circle
            cx="50"
            cy="50"
            r={radius}
            className={`${color} fill-none transition-all duration-500`}
            strokeWidth="8"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
          />
        </svg>
        <div className="absolute inset-0 flex items-center justify-center">
          <span className="text-sm font-mono font-medium">
            {prefix}{value}
          </span>
        </div>
      </div>
      <span className="text-xs text-muted-foreground mt-2">{label}</span>
      <span className="text-[10px] text-muted-foreground">of {max} {unit}</span>
    </div>
  )
}
