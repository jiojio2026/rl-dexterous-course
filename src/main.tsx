import { StrictMode } from "react"
import { createRoot } from "react-dom/client"
import { BrowserRouter } from "react-router"
import { LucideProvider } from "lucide-react"
import "katex/dist/katex.min.css"
import "./index.css"
import { applyStoredTheme } from "@/kit"
import { App } from "./App"

applyStoredTheme()

const basename = import.meta.env.BASE_URL.replace(/\/+$/, "") || "/"

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <LucideProvider strokeWidth={1.65}>
      <BrowserRouter basename={basename}>
        <App />
      </BrowserRouter>
    </LucideProvider>
  </StrictMode>,
)
