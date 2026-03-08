import { StatsCards } from "@/components/dashboard/stats-cards"
import { PerformanceChart } from "@/components/dashboard/performance-chart"
import { RecentExperiments } from "@/components/dashboard/recent-experiments"
import { SidebarTrigger } from "@/components/ui/sidebar"

export default function DashboardPage() {
  return (
    <div className="flex flex-col min-h-screen">
      <header className="sticky top-0 z-10 flex h-14 items-center gap-4 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 px-6">
        <SidebarTrigger className="-ml-2" />
        <div className="flex-1">
          <h1 className="text-lg font-semibold">Dashboard</h1>
        </div>
      </header>
      <div className="flex-1 p-6 space-y-6">
        <StatsCards />
        <div className="grid gap-6 lg:grid-cols-2">
          <PerformanceChart />
          <RecentExperiments />
        </div>
      </div>
    </div>
  )
}
