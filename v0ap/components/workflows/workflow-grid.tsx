"use client"

import Link from "next/link"
import {
  Dna,
  FlaskConical,
  Microscope,
  TestTube,
  Beaker,
  Pipette,
  Plus,
} from "lucide-react"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"

type Difficulty = "Easy" | "Medium" | "Hard"

interface Workflow {
  id: string
  name: string
  description: string
  icon: React.ComponentType<{ className?: string }>
  difficulty: Difficulty
}

const workflows: Workflow[] = [
  {
    id: "pcr-amplification",
    name: "PCR Amplification",
    description: "Polymerase chain reaction to amplify specific DNA sequences",
    icon: Dna,
    difficulty: "Medium",
  },
  {
    id: "elisa-readout",
    name: "ELISA Readout",
    description: "Enzyme-linked immunosorbent assay for protein detection",
    icon: Microscope,
    difficulty: "Easy",
  },
  {
    id: "dna-extraction",
    name: "DNA Extraction",
    description: "Isolate and purify DNA from biological samples",
    icon: TestTube,
    difficulty: "Easy",
  },
  {
    id: "rna-sequencing-prep",
    name: "RNA Sequencing Prep",
    description: "Prepare RNA libraries for next-generation sequencing",
    icon: FlaskConical,
    difficulty: "Hard",
  },
  {
    id: "gel-electrophoresis",
    name: "Gel Electrophoresis",
    description: "Separate DNA fragments by size using agarose gel",
    icon: Beaker,
    difficulty: "Easy",
  },
  {
    id: "cell-culture-passage",
    name: "Cell Culture Passage",
    description: "Maintain and propagate cell lines for experiments",
    icon: Pipette,
    difficulty: "Medium",
  },
]

const difficultyColors: Record<Difficulty, string> = {
  Easy: "bg-success/10 text-success border-success/20",
  Medium: "bg-warning/10 text-warning border-warning/20",
  Hard: "bg-destructive/10 text-destructive border-destructive/20",
}

export function WorkflowGrid() {
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
      {workflows.map((workflow) => (
        <Card
          key={workflow.id}
          className="border-border/50 hover:border-primary/50 transition-colors group"
        >
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary group-hover:bg-primary/20 transition-colors">
                <workflow.icon className="h-5 w-5" />
              </div>
              <Badge variant="outline" className={difficultyColors[workflow.difficulty]}>
                {workflow.difficulty}
              </Badge>
            </div>
            <CardTitle className="text-base mt-3">{workflow.name}</CardTitle>
            <CardDescription className="text-sm line-clamp-2">
              {workflow.description}
            </CardDescription>
          </CardHeader>
          <CardFooter className="pt-0">
            <Button asChild className="w-full" size="sm">
              <Link href={`/workflows/${workflow.id}`}>
                Run Workflow
              </Link>
            </Button>
          </CardFooter>
        </Card>
      ))}
      
      {/* Create Custom Workflow Card */}
      <Card className="border-border/50 border-dashed hover:border-primary/50 transition-colors group cursor-pointer">
        <CardContent className="flex flex-col items-center justify-center h-full min-h-[200px] text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-muted group-hover:bg-primary/10 transition-colors mb-4">
            <Plus className="h-6 w-6 text-muted-foreground group-hover:text-primary transition-colors" />
          </div>
          <h3 className="font-medium text-muted-foreground group-hover:text-foreground transition-colors">
            Create Custom Workflow
          </h3>
          <p className="text-sm text-muted-foreground mt-1">
            Design your own experiment
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
