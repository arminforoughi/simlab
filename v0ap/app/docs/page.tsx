import { SidebarTrigger } from "@/components/ui/sidebar"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { BookOpen, Code, FlaskConical, GraduationCap, Lightbulb, Zap } from "lucide-react"

const docs = [
  {
    title: "Getting Started",
    description: "Learn the basics of SimLab and run your first experiment",
    icon: Lightbulb,
    badge: "Beginner",
  },
  {
    title: "Workflow Reference",
    description: "Complete documentation for all available workflows",
    icon: FlaskConical,
    badge: "Reference",
  },
  {
    title: "RL Agent Architecture",
    description: "Deep dive into the REINFORCE algorithm implementation",
    icon: GraduationCap,
    badge: "Advanced",
  },
  {
    title: "API Documentation",
    description: "REST API endpoints for programmatic access",
    icon: Code,
    badge: "Developer",
  },
  {
    title: "Best Practices",
    description: "Tips for optimizing experiment success rates",
    icon: Zap,
    badge: "Guide",
  },
  {
    title: "OpenEnv Integration",
    description: "Connect SimLab with the OpenEnv ecosystem",
    icon: BookOpen,
    badge: "Integration",
  },
]

export default function DocsPage() {
  return (
    <div className="flex flex-col min-h-screen">
      <header className="sticky top-0 z-10 flex h-14 items-center gap-4 border-b bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 px-6">
        <SidebarTrigger className="-ml-2" />
        <div className="flex-1">
          <h1 className="text-lg font-semibold">Documentation</h1>
        </div>
      </header>
      <div className="flex-1 p-6">
        <div className="mb-6">
          <h2 className="text-2xl font-bold tracking-tight">Documentation</h2>
          <p className="text-muted-foreground">
            Learn how to use SimLab effectively
          </p>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {docs.map((doc) => (
            <Card
              key={doc.title}
              className="border-border/50 hover:border-primary/50 transition-colors cursor-pointer group"
            >
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between">
                  <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary group-hover:bg-primary/20 transition-colors">
                    <doc.icon className="h-5 w-5" />
                  </div>
                  <Badge variant="secondary" className="text-xs">
                    {doc.badge}
                  </Badge>
                </div>
                <CardTitle className="text-base mt-3">{doc.title}</CardTitle>
                <CardDescription className="text-sm">
                  {doc.description}
                </CardDescription>
              </CardHeader>
            </Card>
          ))}
        </div>
      </div>
    </div>
  )
}
