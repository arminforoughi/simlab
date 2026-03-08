"use client"

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

type ExperimentResult = "success" | "partial" | "fail"

interface Experiment {
  id: string
  workflow: string
  preset: string
  result: ExperimentResult
  time: string
  cost: string
}

const recentExperiments: Experiment[] = [
  { id: "1", workflow: "PCR Amplification", preset: "65°C / 30 cycles", result: "success", time: "42 min", cost: "$23.50" },
  { id: "2", workflow: "ELISA Readout", preset: "37°C / standard", result: "success", time: "85 min", cost: "$45.00" },
  { id: "3", workflow: "DNA Extraction", preset: "conservative", result: "partial", time: "38 min", cost: "$18.25" },
  { id: "4", workflow: "RNA Sequencing Prep", preset: "high-yield", result: "fail", time: "120 min", cost: "$89.00" },
  { id: "5", workflow: "Gel Electrophoresis", preset: "1% agarose", result: "success", time: "55 min", cost: "$12.00" },
  { id: "6", workflow: "Cell Culture Passage", preset: "70% confluence", result: "success", time: "25 min", cost: "$8.50" },
]

const resultStyles: Record<ExperimentResult, string> = {
  success: "bg-success/10 text-success border-success/20",
  partial: "bg-warning/10 text-warning border-warning/20",
  fail: "bg-destructive/10 text-destructive border-destructive/20",
}

export function RecentExperiments() {
  return (
    <Card className="border-border/50">
      <CardHeader>
        <CardTitle>Recent Experiments</CardTitle>
        <CardDescription>
          Latest experiment runs and their results
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow className="border-border/50 hover:bg-transparent">
              <TableHead className="text-muted-foreground">Workflow</TableHead>
              <TableHead className="text-muted-foreground">Preset</TableHead>
              <TableHead className="text-muted-foreground">Result</TableHead>
              <TableHead className="text-muted-foreground text-right">Time</TableHead>
              <TableHead className="text-muted-foreground text-right">Cost</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {recentExperiments.map((exp) => (
              <TableRow key={exp.id} className="border-border/50">
                <TableCell className="font-medium">{exp.workflow}</TableCell>
                <TableCell className="font-mono text-sm text-muted-foreground">{exp.preset}</TableCell>
                <TableCell>
                  <Badge variant="outline" className={resultStyles[exp.result]}>
                    {exp.result}
                  </Badge>
                </TableCell>
                <TableCell className="text-right font-mono text-sm">{exp.time}</TableCell>
                <TableCell className="text-right font-mono text-sm">{exp.cost}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}
