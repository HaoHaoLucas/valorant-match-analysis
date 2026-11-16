/* Injected into rib.gg. window.__vctInit() builds the queue; window.__vctStep(n) returns a gzip bundle. */
(function () {
  const VCT_CIRCUIT = "Valorant Champions Tour 2026";
  const VCL_CIRCUIT = "Valorant Challengers League 2026";

  const EVENTS = [
    { id: 35, name: "VCT 2026: Americas Stage 1", slug: "vct-2026-americas-stage-1", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 115, name: "VCT 2026: EMEA Stage 1", slug: "vct-2026-emea-stage-1", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 43, name: "VCT 2026: Americas Stage 2", slug: "vct-2026-americas-stage-2", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 76, name: "VCT 2026: EMEA Stage 2", slug: "vct-2026-emea-stage-2", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 85, name: "VCT 2026: Pacific Stage 2", slug: "vct-2026-pacific-stage-2", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 104, name: "VCT 2026: China Stage 2", slug: "vct-2026-china-stage-2", circuit: VCT_CIRCUIT, tier: "VCT" },
    { id: 151, name: "Valorant Champions 2026", slug: "valorant-champions-2026", circuit: VCT_CIRCUIT, tier: "VCT" },
  ];

  // Names/slugs follow VLR.gg Challengers League 2026, not rib.gg's VCL labels.
  const VCL_EVENTS = [
    {
      id: 4,
      name: "Challengers 2026: LATAM South ACE Stage 2",
      slug: "challengers-2026-latam-south-ace-stage-2",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2780/challengers-2026-latam-south-ace-stage-2",
    },
    {
      id: 7,
      name: "Challengers 2026: Brazil Gamers Club Stage 2",
      slug: "challengers-2026-brazil-gamers-club-stage-2",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2962/challengers-2026-brazil-gamers-club-stage-2",
      stageMap: { "Group Stage": "Regular Phase" },
    },
    {
      id: 13,
      name: "Challengers 2026: EMEA Stage 3",
      slug: "challengers-2026-emea-stage-3",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/3016/challengers-2026-emea-stage-3",
    },
    {
      id: 16,
      name: "Challengers 2026: EMEA Last Chance Qualifier",
      slug: "challengers-2026-emea-last-chance-qualifier",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/3018/challengers-2026-emea-last-chance-qualifier",
    },
    {
      id: 27,
      name: "Challengers 2026: North America ACE Stage 3",
      slug: "challengers-2026-north-america-ace-stage-3",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2858/challengers-2026-north-america-ace-stage-3",
    },
    {
      id: 95,
      name: "Challengers 2026: LATAM North ACE Stage 2",
      slug: "challengers-2026-latam-north-ace-stage-2",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2779/challengers-2026-latam-north-ace-stage-2",
    },
    {
      id: 140,
      name: "Challengers 2026: Korea WDG Split 2",
      slug: "challengers-2026-korea-wdg-split-2",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2973/challengers-2026-korea-wdg-split-2",
    },
    {
      id: 165,
      name: "Challengers 2026: Japan Season Finals",
      slug: "challengers-2026-japan-season-finals",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/2991/challengers-2026-japan-season-finals",
    },
    {
      id: 168,
      name: "VCL 26: Americas Last Chance Qualifier",
      slug: "vcl-26-americas-last-chance-qualifier",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/3063/vcl-26-americas-last-chance-qualifier",
    },
    {
      id: 182,
      name: "VCL 26: Latin America Finals",
      slug: "vcl-26-latin-america-finals",
      circuit: VCL_CIRCUIT,
      tier: "VCL",
      vlr_url: "https://www.vlr.gg/event/3062/vcl-26-latin-america-finals",
    },
  ];

  function slug(value, fallback) {
    const text = String(value || "")
      .trim()
      .replace(/[^\p{L}\p{N}._-]+/gu, "_")
      .replace(/_+/g, "_")
      .replace(/^_|_$/g, "")
      .slice(0, 80);
    return text || fallback || "unknown";
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  async function gzipB64(text) {
    const buf = await new Response(
      new Blob([text]).stream().pipeThrough(new CompressionStream("gzip"))
    ).arrayBuffer();
    const bytes = new Uint8Array(buf);
    let binary = "";
    for (let i = 0; i < bytes.length; i += 0x8000) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return btoa(binary);
  }

  async function postAudit(entry) {
    try {
      const response = await fetch("http://127.0.0.1:8765/audit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(entry),
      });
      return response.ok;
    } catch (err) {
      // Download progress must not stop when the local audit endpoint is unavailable.
      return false;
    }
  }

  async function recordHarvestFailure(job, status, phase, extra) {
    const entry = Object.assign(
      {
        event_id: job.event_id,
        map_id: job.map_id,
        series_id: job.series_id,
        status,
        phase,
        source_url: job.api_url,
      },
      extra || {}
    );
    window.__vct.failed.push(entry);
    await postAudit(entry);
    return entry;
  }

  let lastChallengeSolve = 0;

  async function solveChallenge() {
    const now = Date.now();
    const wait = 12000 - (now - lastChallengeSolve);
    if (wait > 0) {
      await sleep(wait);
      return;
    }
    lastChallengeSolve = Date.now();
    const iframe = document.createElement("iframe");
    iframe.setAttribute("style", "position:fixed;width:1px;height:1px;opacity:0;border:0");
    iframe.src = "/api/events/104/matches?vct=challenge&t=" + Date.now();
    document.body.appendChild(iframe);
    await sleep(6000);
    try {
      iframe.remove();
    } catch (err) {}
  }

  async function ribFetch(url, options) {
    let last = null;
    for (let attempt = 0; attempt < 8; attempt++) {
      last = await fetch(url, options);
      if (last.status === 404 || last.ok) return last;
      const mitigated = last.headers && last.headers.get("x-vercel-mitigated");
      if (last.status === 429 || mitigated === "challenge") {
        await solveChallenge();
        continue;
      }
      await sleep(1200 * (attempt + 1));
    }
    return last;
  }

  if (!window.__vct || !Array.isArray(window.__vct.queue) || !window.__vct.queue.length) {
    window.__vct = {
      status: "idle",
      queue: [],
      events: [],
      cursor: 0,
      saved: 0,
      skipped: 0,
      failed: [],
    };
  }

  window.__vctInit = async function (existingIds, options) {
    const have = new Set(existingIds || []);
    window.__vct.have = have;
    const tier = options && options.tier;
    const list = tier === "VCL" ? VCL_EVENTS : tier === "VCT" ? EVENTS : EVENTS.concat(VCL_EVENTS);
    const eventsOut = [];
    const queue = [];
    for (const event of list) {
      const listed = await (await ribFetch("/api/events/" + event.id + "/matches")).json();
      const matches = (listed.matches || []).filter((item) => item.status === "completed");
      const other = (listed.matches || []).length - matches.length;
      const eventDir = slug(event.name);
      const stages = [...new Set(matches.map((item) => item.stage).filter(Boolean))];
      eventsOut.push({
        event_id: event.id,
        event_name: event.name,
        slug: event.slug,
        circuit: event.circuit,
        tier: event.tier,
        vlr_url: event.vlr_url || null,
        stages,
        completed_matches: matches.length,
        other_matches: other,
        source: "https://rib.gg/events/" + event.id + "/" + event.slug,
      });
      for (const match of matches) {
        const teamA = ((match.teamA && match.teamA.name) || "TBD").trim();
        const teamB = ((match.teamB && match.teamB.name) || "TBD").trim();
        const matchName = teamA + " vs " + teamB;
        const stageName = (event.stageMap && event.stageMap[match.stage]) || match.stage || "Unknown Stage";
        const matchDir =
          eventDir + "/" + slug(stageName, "Stage") + "/" + match.id + "_" + slug(teamA) + "_vs_" + slug(teamB);
        for (let n = 1; n <= 5; n++) {
          const mapId = match.id + "-m" + n;
          queue.push({
            event_id: event.id,
            event_name: event.name,
            circuit: event.circuit,
            tier: event.tier,
            vlr_url: event.vlr_url || null,
            stage: stageName,
            series_id: match.id,
            match_name: matchName,
            teams: [teamA, teamB],
            map_number: n,
            map_id: mapId,
            start_date: match.dayId,
            match_dir: matchDir,
            source_url: "https://rib.gg/matches/" + match.id + "?map=" + mapId + "&mstab=Replay",
            api_url: "https://rib.gg/api/matches/" + match.id + "/replay-data?mapId=" + mapId,
          });
        }
      }
    }
    window.__vct.status = queue.length ? "ready" : "done";
    window.__vct.queue = queue;
    window.__vct.events = eventsOut;
    window.__vct.cursor = 0;
    window.__vct.saved = 0;
    window.__vct.skipped = 0;
    window.__vct.failed = [];
    window.__vct.skipSeries = new Set();
    window.__vct.posted = 0;
    return {
      status: window.__vct.status,
      events: eventsOut,
      queue_len: queue.length,
      skipped_existing: window.__vct.skipped,
      failed: window.__vct.failed,
    };
  };

  window.__vctStep = async function (batchSize) {
    const n = Math.max(1, Math.min(batchSize || 3, 8));
    const queue = window.__vct.queue || [];
    const have = window.__vct.have || new Set();
    const skipSeries = window.__vct.skipSeries || (window.__vct.skipSeries = new Set());
    const items = [];
    while (items.length < n && window.__vct.cursor < queue.length) {
      const job = queue[window.__vct.cursor++];
      window.__vct.status = "running";
      window.__vct.current = job.map_id;
      if (skipSeries.has(job.series_id)) {
        window.__vct.skipped += 1;
        continue;
      }
      if (have.has(job.map_id)) {
        window.__vct.skipped += 1;
        continue;
      }
      await sleep(400);
      const response = await ribFetch(job.api_url.replace("https://rib.gg", ""));
      if (response.status === 404) {
        await recordHarvestFailure(job, 404, "get");
        skipSeries.add(job.series_id);
        continue;
      }
      if (!response.ok) {
        await recordHarvestFailure(job, response.status, "get");
        continue;
      }
      const text = await response.text();
      let parsed = null;
      try {
        parsed = JSON.parse(text);
      } catch (err) {
        await recordHarvestFailure(job, "bad-json", "decode");
        continue;
      }
      const replayData = parsed && parsed.replayData;
      const rounds = replayData && Array.isArray(replayData.rounds) ? replayData.rounds.length : 0;
      if (!rounds) {
        await recordHarvestFailure(job, "bad-file", "decode", { issues: ["rounds_missing"] });
        skipSeries.add(job.series_id);
        continue;
      }
      const mapName = replayData.map || "unknown";
      const rel = job.match_dir + "/m" + job.map_number + "_" + slug(mapName) + ".json";
      const catalog = {
        event_id: job.event_id,
        event_name: job.event_name,
        circuit: job.circuit,
        tier: job.tier,
        vlr_url: job.vlr_url,
        stage: job.stage,
        series_id: job.series_id,
        match_name: job.match_name,
        teams: job.teams,
        map_number: job.map_number,
        map_id: job.map_id,
        map_name: mapName,
        start_date: job.start_date,
        completed: true,
        rounds,
        source_url: job.source_url,
        api_url: job.api_url,
        download_status: "downloaded",
      };
      items.push({ rel, catalog, gz_b64: await gzipB64(text) });
      have.add(job.map_id);
      window.__vct.saved += 1;
    }
    if (window.__vct.cursor >= queue.length) window.__vct.status = "done";
    const payload = JSON.stringify({
      status: window.__vct.status,
      cursor: window.__vct.cursor,
      queue_len: queue.length,
      saved: window.__vct.saved,
      failed: window.__vct.failed.length,
      remaining: Math.max(0, queue.length - window.__vct.cursor),
      items,
    });
    window.__vctLast = payload;
    return payload;
  };

  window.__vctRepeat = function () {
    return window.__vctLast || JSON.stringify({ status: window.__vct.status, items: [] });
  };

  window.__vctStatus = function () {
    const q = window.__vct || {};
    const queue = q.queue || [];
    return JSON.stringify({
      status: q.status,
      pumping: !!q.pumping,
      cursor: q.cursor || 0,
      queue_len: queue.length,
      saved: q.saved || 0,
      posted: q.posted || 0,
      skipped: q.skipped || 0,
      failed: (q.failed || []).length,
      remaining: Math.max(0, queue.length - (q.cursor || 0)),
      current: q.current || null,
      last_error: (q.failed || []).slice(-1)[0] || null,
    });
  };

  async function postLocal(rel, catalog, text) {
    const response = await fetch("http://127.0.0.1:8765/save", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Relpath": encodeURIComponent(rel),
        "X-Catalog-B64": btoa(unescape(encodeURIComponent(JSON.stringify(catalog)))),
        "X-Kind": "replay",
      },
      body: text,
    });
    if (!response.ok) {
      const error = new Error("save " + response.status);
      error.auditWritten = response.status === 422;
      throw error;
    }
    return true;
  }

  window.__vctRun = async function (maxItems) {
    const n = Math.max(1, Math.min(maxItems || 6, 20));
    const queue = window.__vct.queue || [];
    const have = window.__vct.have || new Set();
    const skipSeries = window.__vct.skipSeries || (window.__vct.skipSeries = new Set());
    let posted = 0;
    while (posted < n && window.__vct.cursor < queue.length) {
      const job = queue[window.__vct.cursor++];
      window.__vct.status = "running";
      window.__vct.current = job.map_id;
      if (skipSeries.has(job.series_id)) {
        window.__vct.skipped += 1;
        continue;
      }
      if (have.has(job.map_id)) {
        window.__vct.skipped += 1;
        continue;
      }
      await sleep(400);
      const response = await ribFetch(job.api_url.replace("https://rib.gg", ""));
      if (response.status === 404) {
        await recordHarvestFailure(job, 404, "get");
        skipSeries.add(job.series_id);
        continue;
      }
      if (!response.ok) {
        await recordHarvestFailure(job, response.status, "get");
        continue;
      }
      const text = await response.text();
      let parsed = null;
      try {
        parsed = JSON.parse(text);
      } catch (err) {
        await recordHarvestFailure(job, "bad-json", "decode");
        continue;
      }
      const replayData = parsed && parsed.replayData;
      const rounds = replayData && Array.isArray(replayData.rounds) ? replayData.rounds.length : 0;
      if (!rounds) {
        await recordHarvestFailure(job, "bad-file", "decode", { issues: ["rounds_missing"] });
        skipSeries.add(job.series_id);
        continue;
      }
      const mapName = replayData.map || "unknown";
      const rel = job.match_dir + "/m" + job.map_number + "_" + slug(mapName) + ".json";
      const catalog = {
        event_id: job.event_id,
        event_name: job.event_name,
        circuit: job.circuit,
        tier: job.tier,
        vlr_url: job.vlr_url,
        stage: job.stage,
        series_id: job.series_id,
        match_name: job.match_name,
        teams: job.teams,
        map_number: job.map_number,
        map_id: job.map_id,
        map_name: mapName,
        start_date: job.start_date,
        completed: true,
        rounds,
        source_url: job.source_url,
        api_url: job.api_url,
        download_status: "downloaded",
      };
      try {
        await postLocal(rel, catalog, text);
      } catch (err) {
        if (err && err.auditWritten) {
          window.__vct.failed.push({ map_id: job.map_id, series_id: job.series_id, status: "bad-file", phase: "post" });
        } else {
          await recordHarvestFailure(job, String(err), "post");
        }
        continue;
      }
      have.add(job.map_id);
      window.__vct.saved += 1;
      window.__vct.posted = (window.__vct.posted || 0) + 1;
      posted += 1;
    }
    if (window.__vct.cursor >= queue.length) window.__vct.status = "done";
    return window.__vctStatus();
  };

  window.__vctStartPump = function () {
    if (window.__vct.pumping) return "already-pumping";
    window.__vct.pumping = true;
    (async function () {
      try {
        while (window.__vct.cursor < (window.__vct.queue || []).length) {
          await window.__vctRun(4);
        }
        window.__vct.status = "done";
      } catch (err) {
        window.__vct.failed.push({ map_id: "pump", status: String(err), phase: "pump" });
        window.__vct.status = "error";
      } finally {
        window.__vct.pumping = false;
      }
    })();
    return "pump-started";
  };

  return "vct-helpers-ready";
})();
