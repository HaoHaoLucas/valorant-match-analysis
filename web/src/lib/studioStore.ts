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
  at?: { mapId: string; mapName?: string; roundNum: number; ms: number; clipId?: string };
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

export function clampClipWindow(
  startMs: number,
  endMs: number,
  durationMs: number,
): { startMs: number; endMs: number } {
  const maxMs = Math.max(0, Math.round(durationMs));
  const minSpan = maxMs >= 100 ? 100 : 0;
  let start = Math.max(0, Math.round(Number.isFinite(startMs) ? startMs : 0));
  let end = Math.max(0, Math.round(Number.isFinite(endMs) ? endMs : 0));
  if (maxMs > 0) {
    end = Math.min(maxMs, end);
    start = Math.min(Math.max(0, maxMs - minSpan), start);
    if (end <= start) {
      end = Math.min(maxMs, start + minSpan);
      if (end <= start) start = Math.max(0, end - minSpan);
    }
  } else if (end <= start) {
    end = start + 100;
  }
  return { startMs: start, endMs: end };
}

export function expandWindowForMoment(
  startMs: number,
  endMs: number,
  currentMs: number,
  durationMs: number,
): { startMs: number; endMs: number } {
  const clamped = clampClipWindow(startMs, endMs, durationMs);
  const maxMs = Math.max(0, Math.round(durationMs));
  const atMs = maxMs > 0 ? Math.min(maxMs, Math.max(0, Math.round(currentMs))) : Math.max(0, Math.round(currentMs));
  if (atMs >= clamped.startMs && atMs <= clamped.endMs) return clamped;
  const nextStart = Math.min(clamped.startMs, Math.max(0, atMs - 5000));
  const nextEnd = Math.max(clamped.endMs, maxMs > 0 ? Math.min(maxMs, atMs + 5000) : atMs + 5000);
  return clampClipWindow(nextStart, nextEnd, durationMs);
}

export function noteMatchesClip(
  note: Pick<ObservationNote, "at">,
  clip: FilmClipRef | undefined,
): { matched: boolean; restoreMs: number } {
  if (!clip) return { matched: false, restoreMs: 0 };
  const at = note.at;
  if (!at || clip.mapId !== at.mapId || clip.roundNum !== at.roundNum) {
    return { matched: false, restoreMs: clip.startMs };
  }
  const inWindow = at.ms >= clip.startMs && at.ms <= clip.endMs;
  const idMatches = at.clipId ? clipRefId(clip) === at.clipId : true;
  const matched = idMatches && inWindow;
  return {
    matched,
    restoreMs: matched ? at.ms : clip.startMs,
  };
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
  const rawStart = Math.max(0, tMs - preMs);
  const rawEnd = tMs + 8000;
  const clamped =
    params.durationMs != null && params.durationMs > 0
      ? clampClipWindow(rawStart, rawEnd, params.durationMs)
      : { startMs: rawStart, endMs: Math.max(rawStart, rawEnd) };
  return {
    mapId: params.mapId,
    mapName: params.mapName,
    roundNum: params.roundNum,
    tMs: params.durationMs != null && params.durationMs > 0 ? Math.min(Math.round(params.durationMs), tMs) : tMs,
    startMs: clamped.startMs,
    endMs: clamped.endMs,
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
