"use client"

import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ChartContainer, ChartTooltipContent } from "@/components/ui/chart"

const performanceData = [
  { episode: 0, successRate: 23 },
  { episode: 50, successRate: 31 },
  { episode: 100, successRate: 42 },
  { episode: 150, successRate: 48 },
  { episode: 200, successRate: 56 },
  { episode: 250, successRate: 61 },
  { episode: 300, successRate: 67 },
  { episode: 350, successRate: 72 },
  { episode: 400, successRate: 75 },
  { episode: 450, successRate: 79 },
  { episode: 500, successRate: 82 },
  { episode: 550, successRate: 84 },
  { episode: 600, successRate: 85 },
  { episode: 650, successRate: 87 },
  { episode: 700, successRate: 87.3 },
]

const chartConfig = {
  successRate: {
    label: "Success Rate",
    color: "var(--color-success)",
  },
}

export function PerformanceChart() {
  return (
    <Card className="border-border/50">
      <CardHeader>
        <CardTitle>Agent Performance Over Time</CardTitle>
        <CardDescription>
          Success rate trending upward as the RL agent learns
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={chartConfig} className="h-[300px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={performanceData}>
              <defs>
                <linearGradient id="successGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--color-success)" stopOpacity={0.3} />
                  <stop offset="100%" stopColor="var(--color-success)" stopOpacity={0.05} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" className="stroke-border/50" />
              <XAxis
                dataKey="episode"
                tickLine={false}
                axisLine={false}
                className="text-xs fill-muted-foreground"
                tickFormatter={(value) => `Ep ${value}`}
              />
              <YAxis
                tickLine={false}
                axisLine={false}
                className="text-xs fill-muted-foreground"
                tickFormatter={(value) => `${value}%`}
                domain={[0, 100]}
              />
              <Tooltip content={<ChartTooltipContent />} />
              <Area
                type="monotone"
                dataKey="successRate"
                stroke="var(--color-success)"
                strokeWidth={2}
                fill="url(#successGradient)"
              />
            </AreaChart>
          </ResponsiveContainer>
        </ChartContainer>
      </CardContent>
    </Card>
  )
}
