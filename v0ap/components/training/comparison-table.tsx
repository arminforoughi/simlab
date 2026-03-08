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
import { ArrowUp, ArrowDown, Minus } from "lucide-react"

interface ComparisonRow {
  metric: string
  reinforce: number
  baseline: number
  improvement: number | null
  unit?: string
}

interface ComparisonTableProps {
  data: ComparisonRow[]
}

function ImprovementBadge({ value }: { value: number | null }) {
  if (value === null) {
    return (
      <Badge variant="outline" className="bg-muted/50 text-muted-foreground border-muted">
        <Minus className="h-3 w-3 mr-1" />
        N/A
      </Badge>
    )
  }

  const isPositive = value > 0
  const absValue = Math.abs(value)

  return (
    <Badge
      variant="outline"
      className={
        isPositive
          ? "bg-success/10 text-success border-success/20"
          : "bg-destructive/10 text-destructive border-destructive/20"
      }
    >
      {isPositive ? (
        <ArrowUp className="h-3 w-3 mr-1" />
      ) : (
        <ArrowDown className="h-3 w-3 mr-1" />
      )}
      {absValue}%
    </Badge>
  )
}

export function ComparisonTable({ data }: ComparisonTableProps) {
  if (data.length === 0) return null

  return (
    <Card className="border-border/50 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <CardHeader>
        <CardTitle>Agent Comparison</CardTitle>
        <CardDescription>
          REINFORCE Agent vs Naive Baseline — evaluated on 100 episodes
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow className="border-border/50 hover:bg-transparent">
              <TableHead className="text-muted-foreground">Metric</TableHead>
              <TableHead className="text-muted-foreground text-right">
                <div className="flex flex-col items-end">
                  <span>REINFORCE</span>
                  <Badge variant="secondary" className="text-[10px] mt-1">Agent</Badge>
                </div>
              </TableHead>
              <TableHead className="text-muted-foreground text-right">
                <div className="flex flex-col items-end">
                  <span>Naive</span>
                  <Badge variant="outline" className="text-[10px] mt-1">Baseline</Badge>
                </div>
              </TableHead>
              <TableHead className="text-muted-foreground text-right">Improvement</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {data.map((row) => (
              <TableRow key={row.metric} className="border-border/50">
                <TableCell className="font-medium">{row.metric}</TableCell>
                <TableCell className="text-right font-mono">
                  {row.unit === "$" && "$"}
                  {row.reinforce}
                  {row.unit === "%" && "%"}
                  {row.unit === "min" && " min"}
                </TableCell>
                <TableCell className="text-right font-mono text-muted-foreground">
                  {row.unit === "$" && "$"}
                  {row.baseline}
                  {row.unit === "%" && "%"}
                  {row.unit === "min" && " min"}
                </TableCell>
                <TableCell className="text-right">
                  <ImprovementBadge value={row.improvement} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}
