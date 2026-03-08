"use client"

import { useState } from "react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Progress } from "@/components/ui/progress"
import { Play, Square } from "lucide-react"
import { Field, FieldLabel } from "@/components/ui/field"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

const WORKFLOWS = [
  { id: "pcr-amplification", label: "PCR Amplification" },
  { id: "elisa-readout", label: "ELISA Readout" },
] as const

interface TrainingControlsProps {
  isTraining: boolean
  progress: number
  currentEpisode: number
  totalEpisodes: number
  onStartTraining: (episodes: number, lr: number, maxTrials: number, workflowId: string) => void
}

export function TrainingControls({
  isTraining,
  progress,
  currentEpisode,
  totalEpisodes,
  onStartTraining,
}: TrainingControlsProps) {
  const [episodes, setEpisodes] = useState([1000])
  const [learningRate, setLearningRate] = useState([0.003])
  const [maxTrials, setMaxTrials] = useState([4])
  const [workflowId, setWorkflowId] = useState<string>("pcr-amplification")

  return (
    <Card className="border-border/50 h-fit">
      <CardHeader className="pb-4">
        <CardTitle className="text-base">Training Configuration</CardTitle>
      </CardHeader>
      <CardContent className="space-y-6">
        <Field>
          <FieldLabel>Protocol</FieldLabel>
          <Select value={workflowId} onValueChange={setWorkflowId} disabled={isTraining}>
            <SelectTrigger className="mt-2">
              <SelectValue placeholder="Select protocol" />
            </SelectTrigger>
            <SelectContent>
              {WORKFLOWS.map((w) => (
                <SelectItem key={w.id} value={w.id}>
                  {w.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field>
          <div className="flex items-center justify-between">
            <FieldLabel>Number of Episodes</FieldLabel>
            <span className="text-sm font-mono text-muted-foreground">{episodes[0]}</span>
          </div>
          <Slider
            value={episodes}
            onValueChange={setEpisodes}
            min={100}
            max={5000}
            step={100}
            className="mt-2"
            disabled={isTraining}
          />
        </Field>

        <Field>
          <div className="flex items-center justify-between">
            <FieldLabel>Learning Rate</FieldLabel>
            <span className="text-sm font-mono text-muted-foreground">{learningRate[0].toFixed(4)}</span>
          </div>
          <Slider
            value={learningRate}
            onValueChange={setLearningRate}
            min={0.0001}
            max={0.01}
            step={0.0001}
            className="mt-2"
            disabled={isTraining}
          />
        </Field>

        <Field>
          <div className="flex items-center justify-between">
            <FieldLabel>Max Trials per Episode</FieldLabel>
            <span className="text-sm font-mono text-muted-foreground">{maxTrials[0]}</span>
          </div>
          <Slider
            value={maxTrials}
            onValueChange={setMaxTrials}
            min={1}
            max={8}
            step={1}
            className="mt-2"
            disabled={isTraining}
          />
        </Field>

        {isTraining && (
          <div className="space-y-2 pt-4 border-t border-border/50">
            <div className="flex items-center justify-between text-sm">
              <span className="text-muted-foreground">Training Progress</span>
              <span className="font-mono">{progress}%</span>
            </div>
            <Progress value={progress} className="h-2" />
            <p className="text-xs text-muted-foreground">
              Episode {currentEpisode} of {totalEpisodes}
            </p>
          </div>
        )}

        <div className="space-y-2 pt-4 border-t border-border/50">
          <Button
            className="w-full"
            onClick={() => onStartTraining(episodes[0], learningRate[0], maxTrials[0], workflowId)}
            disabled={isTraining}
          >
            {isTraining ? (
              <>
                <Square className="h-4 w-4 mr-2 animate-pulse" />
                Training...
              </>
            ) : (
              <>
                <Play className="h-4 w-4 mr-2" />
                Start Training
              </>
            )}
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
