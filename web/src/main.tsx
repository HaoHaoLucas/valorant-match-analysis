import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/inter";
import "@fontsource/rajdhani/600.css";
import "@fontsource/rajdhani/700.css";
import "./index.css";
import App from "./App";
import { ThemeProvider } from "./lib/theme";
import "./studio.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider>
      <App />
    </ThemeProvider>
  </StrictMode>,
);
