"use client"

import { useState, use } from "react"
import { EnvironmentState } from "@/components/workflow-run/environment-state"
import { ExperimentTimeline } from "@/components/workflow-run/experiment-timeline"
import { ProtocolSelection } from "@/components/workflow-run/protocol-selection"
import { SidebarTrigger } from "@/components/ui/sidebar"

const workflowNames: Record<string, string> = {
  "pcr-amplification": "PCR Amplification",
  "elisa-readout": "ELISA Readout",
  "dna-extraction": "DNA Extraction",
  "rna-sequencing-prep": "RNA Sequencing Prep",
  "gel-electrophoresis": "Gel Electrophoresis",
  "cell-culture-passage": "Cell Culture Passage",
}

interface EnvState {
  elapsed_minutes: number
  remaining_budget: number
  inventory: Record<string, number>
  best_result: string
  max_time: number
  max_budget: number
}

interface TimelineEntry {
  title: string
  description: string
  time: string
  status: string
  icon: string
}

interface PresetInfo {
  id: string
  temp: number
  cycles: number
  ratio: string
  status: string
}

export default function WorkflowRunPage({
  params,
}: {
  params: Promise<{ id: string }>
}) {
  const { id } = use(params)
  const workflowName = workflowNames[id] || "Unknown Workflow"

  const [envState, setEnvState] = useState<EnvState | null>(null)
  const [timeline, setTimeline] = useState<TimelineEntry[]>([])
  const [presets, setPresets] = useState<PresetInfo[]>([])
  const [isRunning, setIsRunning] = useState(false)

  const runAI = async () => {
    setIsRunning(true)
    setTimeline([])
    setPresets([])
    setEnvState(null)

    const seed = Math.floor(Math.random() * 100000)
    const res = await fetch("/api/run/ai", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, workflow_id: id }),
    })
    const data = await res.json()

    setEnvState(data.state)
    setPresets(data.presets)

    for (let i = 0; i < data.timeline.length; i++) {
      await new Promise((r) => setTimeout(r, 400))
      setTimeline((prev) => [...prev, data.timeline[i]])
    }

    setIsRunning(false)
  }

  const runNaive = async () => {
    setIsRunning(true)
    setTimeline([])
    setPresets([])
    setEnvState(null)

    const seed = Math.floor(Math.random() * 100000)
    const res = await fetch("/api/run/naive", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, workflow_id: id }),
    })
    const data = await res.json()

    setEnvState(data.state)
    setPresets(data.presets)

    for (let i = 0; i < data.timeline.length; i++) {
      await new Promise((r) => setTimeout(r, 400))
      setTimeline((prev) => [...prev, data.timeline[i]])
    }

    setIsRunning(false)
  }

  const runResearch = async () => {
    setIsRunning(true)
    setTimeline([])
    setPresets([])
    setEnvState(null)

    const seed = Math.floor(Math.random() * 100000)
    const res = await fetch("/api/run/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, workflow_id: id }),
    })
    const data = await res.json()

    setEnvState(data.state)
    setPresets(data.presets)

    for (let i = 0; i < data.timeline.length; i++) {
      await new Promise((r) => setTimeout(r, 400))
      setTimeline((prev) => [...prev, data.timeline[i]])
    }

    setIsRunning(false)
  }

  const runResearchGenerate = async () => {
    setIsRunning(true)
    setTimeline([])
    setPresets([])
    setEnvState(null)

    const seed = Math.floor(Math.random() * 100000)
    const res = await fetch("/api/run/research-generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, workflow_id: id }),
    })
    const data = await res.json()

    setEnvState(data.state)
    setPresets(data.presets)

    for (let i = 0; i < data.timeline.length; i++) {
      await new Promise((r) => setTimeout(r, 400))
      setTimeline((prev) => [...prev, data.timeline[i]])
    }

    setIsRunning(false)
  }

  return (
    <div className="flex flex-col min-h-screen">
      <header className="sticky top-0 z-10 flex h-14 items-center gap-4 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 px-6">
        <SidebarTrigger className="-ml-2" />
        <div className="flex-1">
          <h1 className="text-lg font-semibold">{workflowName}</h1>
        </div>
      </header>
      <div className="flex-1 p-6">
        <div className="grid gap-6 lg:grid-cols-[280px_1fr_320px] h-[calc(100vh-8rem)]">
          <EnvironmentState data={envState} />
          <ExperimentTimeline entries={timeline} />
          <ProtocolSelection
            presets={presets}
            isRunning={isRunning}
            onRunAI={runAI}
            onRunNaive={runNaive}
            onRunResearch={runResearch}
            onRunResearchGenerate={runResearchGenerate}
          />
        </div>
      </div>
    </div>
  )
}
