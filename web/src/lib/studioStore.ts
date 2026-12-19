/** Local storage & session state for Tactical Studio observations, clip queues, and return context. */

import type { TelestratorStroke } from "./telestrator";
import type { ResearchQuery } from "./workspace";

export type FilmClipRef = {
  mapId: string;
  mapName?: string;
  roundNum: number;
  /** Event anchor timestamp in action milliseconds */
  tMs: number;
  /** Clip pre-roll start in action milliseconds */
  startMs: number;
  /** Clip end in action milliseconds */
  endMs: number;
  kind: string;
  actorId?: string;
  targetId?: string;
  label?: string;
  opponent?: string;
  side?: "atk" | "def";
  won?: boolean;
};

export type ObservationSnapshot = {
  title: string;
  hit: number | null;
  den: number;
  unit?: string;
  scopeLabel: string;
  query?: ResearchQuery;
};

export type ObservationNote = {
  id: string;
  title: string;
  note: string;
  created: string;
  snapshot: ObservationSnapshot;
  clips: FilmClipRef[];
  at?: { mapId: string; mapName?: string; roundNum: number; ms: number };
  drawings?: TelestratorStroke[];
  /** Legacy inline Base64 PNG snapshot (kept for backward compatibility). */
  snapshotDataUrl?: string;
  /** IndexedDB key storing the snapshot PNG separately from localStorage metadata. */
  snapshotKey?: string;
};

export type PersistenceResult = {
  ok: boolean;
  notes: ObservationNote[];
  error?: string;
};

export type RecentFilmSession = {
  queue: FilmClipRef[];
  index: number;
  ms: number;
  clipMode: boolean;
  snapshot: ObservationSnapshot;
  label: string;
  at: number;
};

export type EvidenceDrawerReturn = {
  key: string;
  title: string;
  group: "hit" | "other" | "all";
  picks: FilmClipRef[];
  scrollTop: number;
  /** Optional context for non-team views (e.g. player clutch or tempo) */
  extra?: Record<string, string>;
};

const PREFIX = "tactical-studio.v2.";

export function clipRefId(c: Pick<FilmClipRef, "mapId" | "roundNum" | "tMs" | "kind" | "actorId" | "targetId">): string {
  return [c.mapId, c.roundNum, Math.round(c.tMs), c.kind, c.actorId || "", c.targetId || ""].join("/");
}

export function buildClipRef(params: {
  mapId: string;
  mapName?: string;
  roundNum: number;
  tMs: number;
  durationMs?: number;
  kind?: string;
  actorId?: string;
  targetId?: string;
  label?: string;
  opponent?: string;
  side?: "atk" | "def";
  won?: boolean;
}): FilmClipRef {
  const kind = params.kind || "kill";
  const tMs = Math.max(0, Math.round(params.tMs));
  const preMs = kind === "plant" ? 8000 : kind === "cluster" ? 0 : 5000;
  const startMs = Math.max(0, tMs - preMs);
  const rawEnd = tMs + 8000;
  const endMs = params.durationMs != null && params.durationMs > 0 ? Math.min(params.durationMs, rawEnd) : rawEnd;
  return {
    mapId: params.mapId,
    mapName: params.mapName,
    roundNum: params.roundNum,
    tMs,
    startMs,
    endMs: Math.max(startMs, endMs),
    kind,
    actorId: params.actorId,
    targetId: params.targetId,
    label: params.label,
    opponent: params.opponent,
    side: params.side,
    won: params.won,
  };
}

function validClip(c: unknown): c is FilmClipRef {
  if (!c || typeof c !== "object") return false;
  const x = c as FilmClipRef;
  return (
    typeof x.mapId === "string" &&
    x.mapId.length > 0 &&
    Number.isFinite(x.roundNum) &&
    x.roundNum >= 1 &&
    Number.isFinite(x.tMs) &&
    Number.isFinite(x.startMs) &&
    Number.isFinite(x.endMs) &&
    x.startMs >= 0 &&
    x.endMs >= x.startMs
  );
}

function validNote(n: unknown): n is ObservationNote {
  if (!n || typeof n !== "object") return false;
  const x = n as ObservationNote;
  return (
    typeof x.id === "string" &&
    typeof x.title === "string" &&
    x.title.trim().length > 0 &&
    Boolean(x.snapshot?.title) &&
    Array.isArray(x.clips) &&
    x.clips.length > 0 &&
    x.clips.every(validClip)
  );
}

export function readObservations(): ObservationNote[] {
  try {
    const raw = localStorage.getItem(PREFIX + "notes");
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter(validNote) : [];
  } catch {
    return [];
  }
}

export function writeObservations(notes: ObservationNote[]): boolean {
  try {
    localStorage.setItem(PREFIX + "notes", JSON.stringify(notes));
    return true;
  } catch {
    return false;
  }
}

export function addObservation(note: ObservationNote): PersistenceResult {
  const prev = readObservations();
  const next = [note, ...prev.filter(n => n.id !== note.id)];
  if (!writeObservations(next)) {
    return { ok: false, notes: prev, error: "本地存储空间不足，笔记未能保存。可尝试不附带截图重试。" };
  }
  return { ok: true, notes: next };
}

export function deleteObservation(id: string): PersistenceResult {
  const prev = readObservations();
  const next = prev.filter(n => n.id !== id);
  if (!writeObservations(next)) {
    return { ok: false, notes: prev, error: "删除未能写入本地存储。" };
  }
  return { ok: true, notes: next };
}

export function readRecentFilm(): RecentFilmSession | null {
  try {
    const raw = localStorage.getItem(PREFIX + "resume");
    if (!raw) return null;
    const parsed = JSON.parse(raw) as RecentFilmSession;
    if (!parsed || !Array.isArray(parsed.queue) || !parsed.queue.length || !parsed.queue.every(validClip)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function writeRecentFilm(session: RecentFilmSession | null): void {
  try {
    if (!session) localStorage.removeItem(PREFIX + "resume");
    else localStorage.setItem(PREFIX + "resume", JSON.stringify(session));
  } catch {
    /* Optional local resume */
  }
}
