/**
 * External match broadcast registry (links, map pages, and verified round action-zero anchors).
 * Stores only public source URLs, map-to-part mappings, and verified timestamps — never video binaries.
 */

export type BroadcastMapEntry = {
  mapLabel: string;
  page: number;
  cid: string;
  /** Verified action-clock 00:00 timestamps in seconds within this Bilibili part. */
  anchors: Record<number, number>;
};

export type BroadcastSeriesEntry = {
  seriesId: string;
  bvid: string;
  youtubeUrl?: string;
  castLabel: string;
  matchLabel: string;
  maps: Record<string, BroadcastMapEntry>;
};

export type BroadcastInfo = {
  seriesId: string;
  mapId: string;
  bvid: string;
  page: number;
  cid: string;
  mapLabel: string;
  matchLabel: string;
  castLabel: string;
  anchored: boolean;
  anchorZeroSec: number | null;
  videoSec: number | null;
  formattedTime: string | null;
  externalUrl: string;
  embedUrl: string;
  youtubeUrl: string | null;
};

const REGISTRY: Record<string, BroadcastSeriesEntry> = {
  "360": {
    seriesId: "360",
    bvid: "BV1EvME66EYt",
    youtubeUrl: "https://www.youtube.com/watch?v=_m70tneb5_k",
    castLabel: "B站中文解说（夜莲 & babyblue）",
    matchLabel: "2026-07-09 WOL vs TEC",
    maps: {
      "360-m1": {
        mapLabel: "图 1 · Sunset",
        page: 1,
        cid: "39789726209",
        anchors: {
          2: 71,
          11: 1166,
        },
      },
      "360-m2": {
        mapLabel: "图 2 · Haven",
        page: 2,
        cid: "39790513783",
        anchors: {},
      },
    },
  },
};

export function registerBroadcastSeries(entry: BroadcastSeriesEntry): void {
  REGISTRY[entry.seriesId] = entry;
}

export function formatBroadcastTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function findSeriesForMap(mapId: string): { series: BroadcastSeriesEntry; map: BroadcastMapEntry } | null {
  for (const series of Object.values(REGISTRY)) {
    const map = series.maps[mapId];
    if (map) return { series, map };
  }
  return null;
}

export function broadcastAnchorSec(mapId: string, roundNum: number): number | null {
  const hit = findSeriesForMap(mapId);
  if (!hit) return null;
  const zero = hit.map.anchors[Number(roundNum)];
  return Number.isFinite(zero) ? zero : null;
}

export function broadcastVideoSec(mapId: string, roundNum: number, actionMs = 0): number | null {
  const zero = broadcastAnchorSec(mapId, roundNum);
  if (zero == null) return null;
  const actionSec = Number.isFinite(actionMs) ? Math.max(0, actionMs) / 1000 : 0;
  return Math.floor(zero + actionSec);
}

export function getBroadcastInfo(
  mapId: string,
  roundNum: number | null = null,
  actionMs = 0,
): BroadcastInfo | null {
  const hit = findSeriesForMap(mapId);
  if (!hit) return null;
  const { series, map } = hit;
  const zero = roundNum != null ? broadcastAnchorSec(mapId, roundNum) : null;
  const videoSec = roundNum != null ? broadcastVideoSec(mapId, roundNum, actionMs) : null;
  const tPart = videoSec != null ? `&t=${videoSec}` : "";
  return {
    seriesId: series.seriesId,
    mapId,
    bvid: series.bvid,
    page: map.page,
    cid: map.cid,
    mapLabel: map.mapLabel,
    matchLabel: series.matchLabel,
    castLabel: series.castLabel,
    anchored: videoSec != null,
    anchorZeroSec: zero,
    videoSec,
    formattedTime: videoSec != null ? formatBroadcastTime(videoSec) : null,
    externalUrl: `https://www.bilibili.com/video/${series.bvid}/?p=${map.page}${tPart}`,
    embedUrl: `https://player.bilibili.com/player.html?bvid=${series.bvid}&cid=${map.cid}&page=${map.page}${tPart}&autoplay=0`,
    youtubeUrl: series.youtubeUrl || null,
  };
}

export function listBroadcastEntries(): BroadcastSeriesEntry[] {
  return Object.values(REGISTRY);
}
