import { createContext, useContext, useEffect, useLayoutEffect, useMemo, useState, type ReactNode } from "react";

import { parseTheme, type ThemePreference } from "./workspace";
export type { ThemePreference } from "./workspace";
export const THEME_KEY = "fieldwork.theme";
const ThemeContext = createContext({
  preference: "dark" as ThemePreference,
  resolved: "dark" as "light" | "dark",
  setPreference: (_: ThemePreference) => {},
});

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [preference, setPreference] = useState<ThemePreference>(() => {
    try {
      return parseTheme(localStorage.getItem(THEME_KEY));
    } catch {
      return "dark";
    }
  });
  const [systemDark, setSystemDark] = useState(() => matchMedia("(prefers-color-scheme: dark)").matches);
  const resolved = preference === "system" ? (systemDark ? "dark" : "light") : preference;

  useLayoutEffect(() => {
    const media = matchMedia("(prefers-color-scheme: dark)");
    const changed = () => setSystemDark(media.matches);
    const storage = (event: StorageEvent) => {
      if (event.key === THEME_KEY) setPreference(parseTheme(event.newValue));
    };
    media.addEventListener("change", changed);
    window.addEventListener("storage", storage);
    return () => {
      media.removeEventListener("change", changed);
      window.removeEventListener("storage", storage);
    };
  }, []);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = resolved;
    document.documentElement.style.colorScheme = resolved;
    try {
      localStorage.setItem(THEME_KEY, preference);
    } catch {
      /* Session preference remains usable. */
    }
  }, [preference, resolved]);

  const setPreferenceAnimated = useMemo(() => {
    return (next: ThemePreference) => {
      const reduced =
        typeof window !== "undefined" &&
        window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      const doc = document as Document & {
        startViewTransition?: (cb: () => void) => {
          ready?: Promise<unknown>;
          finished?: Promise<unknown>;
          updateCallbackDone?: Promise<unknown>;
        };
      };
      if (!reduced && typeof doc.startViewTransition === "function") {
        const vt = doc.startViewTransition(() => setPreference(next));
        vt?.ready?.catch(() => {});
        vt?.finished?.catch(() => {});
        vt?.updateCallbackDone?.catch(() => {});
      } else {
        setPreference(next);
      }
    };
  }, []);

  return (
    <ThemeContext.Provider
      value={useMemo(
        () => ({ preference, resolved, setPreference: setPreferenceAnimated }),
        [preference, resolved, setPreferenceAnimated],
      )}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export const useTheme = () => useContext(ThemeContext);

export function useMapPalette() {
  const { resolved } = useTheme();
  const read = () => {
    const colors = getComputedStyle(document.documentElement);
    const stops = Array.from({ length: 5 }, (_, i) => colors.getPropertyValue(`--heat-${i}`).trim() || "#4fc4b6");
    return {
      id: document.documentElement.dataset.theme || "dark",
      stops: stops.map(hex => [1, 3, 5].map(n => parseInt(hex.slice(n, n + 2), 16))),
      stroke: colors.getPropertyValue("--well").trim() || "#08090b",
      dot: colors.getPropertyValue("--amber").trim() || "#e5b45b",
    };
  };
  const [palette, setPalette] = useState(read);
  useEffect(() => {
    setPalette(read());
  }, [resolved]);
  return palette;
}
