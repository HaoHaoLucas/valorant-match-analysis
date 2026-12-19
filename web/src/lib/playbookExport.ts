/**
 * Playbook export utilities: structured Markdown briefs & editorial PNG tactical cards.
 */

import { formatClock, formatRoundNum, mapName } from "./display";
import type { ObservationNote } from "./studioStore";
import { downloadDataUrl } from "./telestrator";

export function formatNoteMarkdown(note: ObservationNote): string {
  const metricText =
    note.snapshot.hit != null
      ? `${note.snapshot.hit} / ${note.snapshot.den}`
      : `${note.snapshot.den} ${note.snapshot.unit || "回合"}`;
  const lines: string[] = [
    `## ${note.title}`,
    "",
    `- **样本范围**：${note.snapshot.scopeLabel}`,
    `- **关联指标**：${note.snapshot.title} · \`${metricText}\``,
  ];
  if (note.at) {
    lines.push(
      `- **批注时刻**：${mapName(note.at.mapName || note.at.mapId)} ${formatRoundNum(note.at.roundNum)} \`T+${formatClock(note.at.ms, 3)}\``,
    );
  }
  if (note.note) {
    lines.push("", note.note.trim());
  }
  if (note.clips.length) {
    lines.push("", "| 回合 | 地图 | 窗口 | 标签 |", "|---|---|---|---|");
    for (const c of note.clips) {
      lines.push(
        `| ${formatRoundNum(c.roundNum)} | ${mapName(c.mapName || c.mapId)} | \`${formatClock(c.startMs)}–${formatClock(c.endMs)}\` | ${c.label || "—"} |`,
      );
    }
  }
  return lines.join("\n");
}

export function formatAllNotesMarkdown(notes: ObservationNote[]): string {
  if (!notes.length) return "# Tactical Studio 复盘笔记\n\n暂无笔记。";
  return [
    "# Tactical Studio 复盘笔记",
    "",
    `共 ${notes.length} 条记录`,
    "",
    ...notes.map(n => formatNoteMarkdown(n) + "\n\n---"),
  ].join("\n");
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number,
): string[] {
  const chars = Array.from(text);
  const lines: string[] = [];
  let line = "";
  for (const ch of chars) {
    if (ch === "\n") {
      lines.push(line);
      line = "";
      continue;
    }
    const test = line + ch;
    if (ctx.measureText(test).width > maxWidth && line.length > 0) {
      lines.push(line);
      line = ch;
    } else {
      line = test;
    }
  }
  if (line) lines.push(line);
  return lines;
}

export async function exportBriefCardPng(
  note: ObservationNote,
  theme: "dark" | "light" = "dark",
): Promise<void> {
  const dark = theme === "dark";
  const bg = dark ? "#121519" : "#f4f2ec";
  const card = dark ? "#181c22" : "#ffffff";
  const ink = dark ? "#f1f3f5" : "#15181c";
  const muted = dark ? "#868f9c" : "#5b6472";
  const line = dark ? "#2a303a" : "#ded9cf";
  const accent = "#e5484d";

  const W = 880;
  const pad = 36;
  const innerW = W - pad * 2;

  const tempCanvas = document.createElement("canvas");
  const tctx = tempCanvas.getContext("2d");
  if (!tctx) return;

  tctx.font = '400 15px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif';
  const bodyLines = note.note ? wrapText(tctx, note.note, innerW - 40).slice(0, 6) : [];

  let img: HTMLImageElement | null = null;
  if (note.snapshotDataUrl) {
    img = await new Promise<HTMLImageElement | null>(resolve => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => resolve(null);
      el.src = note.snapshotDataUrl!;
    });
  }

  const snapH = img ? Math.round((innerW - 40) * (img.height / Math.max(1, img.width))) : 0;
  const clipsH = Math.min(note.clips.length, 6) * 28;
  const H =
    148 +
    (bodyLines.length ? bodyLines.length * 24 + 14 : 0) +
    62 +
    (snapH ? Math.min(420, snapH) + 20 : 0) +
    (clipsH ? clipsH + 40 : 0) +
    52;

  const canvas = document.createElement("canvas");
  canvas.width = W * 2;
  canvas.height = H * 2;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(2, 2);

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  ctx.fillStyle = card;
  ctx.fillRect(pad, pad, innerW, H - pad * 2);
  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  ctx.strokeRect(pad + 0.5, pad + 0.5, innerW - 1, H - pad * 2 - 1);
  ctx.fillStyle = accent;
  ctx.fillRect(pad, pad, innerW, 3);

  let y = pad + 32;
  ctx.fillStyle = muted;
  ctx.font = '600 12px "Cascadia Mono", Consolas, monospace';
  ctx.fillText(note.snapshot.scopeLabel.toUpperCase(), pad + 20, y);

  y += 30;
  ctx.fillStyle = ink;
  ctx.font = '700 22px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif';
  ctx.fillText(note.title.slice(0, 42), pad + 20, y);

  if (bodyLines.length) {
    y += 28;
    ctx.fillStyle = muted;
    ctx.font = '400 15px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif';
    for (const ln of bodyLines) {
      ctx.fillText(ln, pad + 20, y);
      y += 24;
    }
    y += 6;
  } else {
    y += 20;
  }

  // Metric box
  ctx.fillStyle = dark ? "#121519" : "#f4f2ec";
  ctx.fillRect(pad + 20, y, innerW - 40, 44);
  ctx.fillStyle = ink;
  ctx.fillRect(pad + 20, y, 3, 44);
  ctx.font = '600 14px "Inter Variable", Inter, "PingFang SC", "Microsoft YaHei UI", sans-serif';
  const metricText =
    note.snapshot.hit != null
      ? `${note.snapshot.hit} / ${note.snapshot.den}`
      : `${note.snapshot.den} ${note.snapshot.unit || "回合"}`;
  ctx.fillText(`${note.snapshot.title} · ${metricText}`, pad + 34, y + 27);
  y += 62;

  if (img && snapH) {
    const drawH = Math.min(420, snapH);
    ctx.drawImage(img, pad + 20, y, innerW - 40, drawH);
    ctx.strokeStyle = line;
    ctx.strokeRect(pad + 20.5, y + 0.5, innerW - 41, drawH - 1);
    y += drawH + 20;
  }

  if (note.clips.length) {
    ctx.fillStyle = muted;
    ctx.font = '600 12px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(`ATTACHED CLIPS (${note.clips.length})`, pad + 20, y + 8);
    y += 22;
    ctx.font = '500 13px "Cascadia Mono", Consolas, monospace';
    for (const c of note.clips.slice(0, 6)) {
      ctx.fillStyle = ink;
      ctx.fillText(
        `${formatRoundNum(c.roundNum)}  ${mapName(c.mapName || c.mapId)}  ${formatClock(c.startMs)}–${formatClock(c.endMs)}${c.label ? `  · ${c.label}` : ""}`,
        pad + 20,
        y + 12,
      );
      y += 28;
    }
  }

  ctx.fillStyle = muted;
  ctx.font = '500 11px "Cascadia Mono", Consolas, monospace';
  ctx.fillText("TACTICAL STUDIO · BRIEF CARD", pad + 20, H - pad - 14);

  const safeTitle = note.title.replace(/[^\w\u4e00-\u9fa5-]+/g, "_").slice(0, 32) || "brief";
  downloadDataUrl(canvas.toDataURL("image/png"), `tactical-brief-${safeTitle}.png`);
}
