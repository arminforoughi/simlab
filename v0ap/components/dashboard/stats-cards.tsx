"use client"

import { Activity, FlaskConical, TrendingUp, DollarSign } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"

const stats = [
  {
    title: "Active Workflows",
    value: "4",
    description: "Currently running",
    icon: Activity,
    trend: "+2 from last hour",
    color: "text-primary",
  },
  {
    title: "Total Experiments",
    value: "1,247",
    description: "All time",
    icon: FlaskConical,
    trend: "+89 this week",
    color: "text-chart-2",
  },
  {
    title: "Success Rate",
    value: "87.3%",
    description: "Overall performance",
    icon: TrendingUp,
    trend: "+4.2% from baseline",
    color: "text-success",
  },
  {
    title: "Budget Spent",
    value: "$12,450",
    description: "This month",
    icon: DollarSign,
    trend: "$3,200 remaining",
    color: "text-warning",
  },
]

export function StatsCards() {
  return (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
      {stats.map((stat) => (
        <Card key={stat.title} className="border-border/50">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground">
              {stat.title}
            </CardTitle>
            <stat.icon className={`h-4 w-4 ${stat.color}`} />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono">{stat.value}</div>
            <p className="text-xs text-muted-foreground mt-1">
              {stat.trend}
            </p>
          </CardContent>
        </Card>
      ))}
    </div>
  )
}
