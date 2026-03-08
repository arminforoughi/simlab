import { WorkflowGrid } from "@/components/workflows/workflow-grid"
import { SidebarTrigger } from "@/components/ui/sidebar"

export default function WorkflowsPage() {
  return (
    <div className="flex flex-col min-h-screen">
      <header className="sticky top-0 z-10 flex h-14 items-center gap-4 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 px-6">
        <SidebarTrigger className="-ml-2" />
        <div className="flex-1">
          <h1 className="text-lg font-semibold">Workflows</h1>
        </div>
      </header>
      <div className="flex-1 p-6">
        <div className="mb-6">
          <h2 className="text-2xl font-bold tracking-tight">Available Workflows</h2>
          <p className="text-muted-foreground">
            Select a workflow to configure and run with the AI agent
          </p>
        </div>
        <WorkflowGrid />
      </div>
    </div>
  )
}
