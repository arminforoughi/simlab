"use client"

import { useState, useCallback } from "react"
import { TrainingControls } from "@/components/training/training-controls"
import { TrainingChart } from "@/components/training/training-chart"
import { ComparisonTable } from "@/components/training/comparison-table"
import { SidebarTrigger } from "@/components/ui/sidebar"

interface ChartPoint {
  episode: number
  reward: number
  successRate: number
}

interface ComparisonRow {
  metric: string
  reinforce: number
  baseline: number
  improvement: number | null
  unit?: string
}

export default function TrainingPage() {
  const [isTraining, setIsTraining] = useState(false)
  const [progress, setProgress] = useState(0)
  const [currentEpisode, setCurrentEpisode] = useState(0)
  const [totalEpisodes, setTotalEpisodes] = useState(0)
  const [chartData, setChartData] = useState<ChartPoint[]>([])
  const [comparison, setComparison] = useState<ComparisonRow[]>([])
  const [isDone, setIsDone] = useState(false)

  const startTraining = useCallback(
    async (episodes: number, lr: number, maxTrials: number, workflowId: string) => {
      setIsTraining(true)
      setIsDone(false)
      setProgress(0)
      setChartData([])
      setComparison([])
      setTotalEpisodes(episodes)

      const res = await fetch("/api/training/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ episodes, lr, max_trials: maxTrials, workflow_id: workflowId }),
      })

      const reader = res.body?.getReader()
      const decoder = new TextDecoder()
      let buffer = ""

      if (!reader) return

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split("\n")
        buffer = lines.pop() || ""

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue
          try {
            const event = JSON.parse(line.slice(6))
            if (event.type === "progress") {
              setProgress(event.progress)
              setCurrentEpisode(event.episode)
              setChartData(event.chartData)
            } else if (event.type === "done") {
              setChartData(event.chartData)
              setComparison(event.comparison)
              setIsDone(true)
            }
          } catch {}
        }
      }

      setIsTraining(false)
    },
    []
  )

  return (
    <div className="flex flex-col min-h-screen">
      <header className="sticky top-0 z-10 flex h-14 items-center gap-4 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 px-6">
        <SidebarTrigger className="-ml-2" />
        <div className="flex-1">
          <h1 className="text-lg font-semibold">Training</h1>
        </div>
      </header>
      <div className="flex-1 p-6 space-y-6">
        <div className="mb-6">
          <h2 className="text-2xl font-bold tracking-tight">Agent Training</h2>
          <p className="text-muted-foreground">
            Train the RL agent to optimize experiment workflows
          </p>
        </div>
        <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
          <TrainingControls
            isTraining={isTraining}
            progress={progress}
            currentEpisode={currentEpisode}
            totalEpisodes={totalEpisodes}
            onStartTraining={startTraining}
          />
          <div className="space-y-6">
            <TrainingChart data={chartData} />
            {isDone && <ComparisonTable data={comparison} />}
          </div>
        </div>
      </div>
    </div>
  )
}
