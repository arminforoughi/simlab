"use client"

import {
  Line,
  LineChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ChartContainer, ChartTooltipContent } from "@/components/ui/chart"

interface ChartPoint {
  episode: number
  reward: number
  successRate: number
}

interface TrainingChartProps {
  data: ChartPoint[]
}

const chartConfig = {
  reward: {
    label: "Reward",
    color: "var(--color-primary)",
  },
  successRate: {
    label: "Success Rate",
    color: "var(--color-success)",
  },
}

export function TrainingChart({ data }: TrainingChartProps) {
  const hasData = data.length > 0

  const rewardDomain: [number, number] = hasData
    ? [
        Math.min(...data.map((d) => d.reward)) - 5,
        Math.max(...data.map((d) => d.reward)) + 5,
      ]
    : [-3, 4]

  return (
    <Card className="border-border/50">
      <CardHeader>
        <CardTitle>Training Progress</CardTitle>
        <CardDescription>
          {hasData
            ? `Live reward curve and success rate — ${data[data.length - 1].episode} episodes`
            : "Start training to see live metrics"}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ChartContainer config={chartConfig} className="h-[350px] w-full">
          {hasData ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-border/50" />
                <XAxis
                  dataKey="episode"
                  tickLine={false}
                  axisLine={false}
                  className="text-xs fill-muted-foreground"
                />
                <YAxis
                  yAxisId="left"
                  tickLine={false}
                  axisLine={false}
                  className="text-xs fill-muted-foreground"
                  domain={rewardDomain}
                  tickFormatter={(value) => value.toFixed(0)}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  tickLine={false}
                  axisLine={false}
                  className="text-xs fill-muted-foreground"
                  domain={[0, 100]}
                  tickFormatter={(value) => `${value}%`}
                />
                <Tooltip content={<ChartTooltipContent />} />
                <Legend />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="reward"
                  stroke="var(--color-primary)"
                  strokeWidth={2}
                  dot={false}
                  name="Reward"
                  isAnimationActive={false}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="successRate"
                  stroke="var(--color-success)"
                  strokeWidth={2}
                  dot={false}
                  name="Success Rate (%)"
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="h-full flex items-center justify-center text-muted-foreground">
              Configure parameters and click Start Training
            </div>
          )}
        </ChartContainer>
      </CardContent>
    </Card>
  )
}
