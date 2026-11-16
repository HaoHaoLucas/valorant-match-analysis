"""Real Chromium UI checks with synthetic spatial fixtures, never accuracy evidence.

Run against a local Vite server: .venv-vod/Scripts/python web/tests/verify_enrichment_skills.py
All generated media and reports use a temporary directory on C, not the real dataset.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

import imageio_ffmpeg
from playwright.sync_api import expect, sync_playwright


def run(base: str, channel: str | None = None) -> dict:
    quality = dict(status="candidate", method="observed", score=.5, time_error_ms=200,
                   spatial_error_percent=None, reason="Synthetic interaction test only")
    evidence = dict(asset_id="qa-synthetic-clip", video_ms=1500, frame_ms=1000 / 30)
    samples = [dict(video_ms=1500 + i * 100, action_ms=500 + i * 100,
                    alignment_error_ms=100, observation_error_ms=34, point=point)
               for i, point in enumerate([[13, 87], [16, 84], [18, 82]])]
    spatial = dict(id="qa-path", kind="path", coordinate_space="plot_percent", map_asset_version="qa-v1",
                   samples=samples, evidence=[evidence], direction=None, alignment_version="qa-clock",
                   quality=quality, association=dict(status="ambiguous", candidate_cast_ids=["cast-0", "cast-1"], reason="Synthetic ambiguity"))
    observations = []
    for i in range(18):
        observations.append(dict(id=f"skill-{i}", cast_id=f"cast-{i}", player_id="1" if i % 2 == 0 else "2",
            agent="sova", ability_id="shock-bolt", family="projectile", cast_action_ms=500 + i * 100,
            cast_video_ms=1500 + i * 100, cast_video_window_ms=dict(earliest_ms=1400 + i * 100, latest_ms=1600 + i * 100),
            cast_pos_rib=dict(x=50, y=50), direction_rib=dict(dx=1, dy=0, snapshot_dt_ms=-90), trajectory_rib=[],
            evidence=[evidence], quality=quality, provenance="rib_cast", visual_status="candidate" if i == 0 else "unobserved",
            event_role="cast_source", repeat_group_id=None, canonical_cast_id=None, source_event_ids=[f"cast-{i}"],
            alignment_version="qa-clock", alignment_error_ms=100, reason="Synthetic interaction test only", visual_spatial=[spatial] if i == 0 else []))
    observations[1].update(evidence=[], cast_video_ms=None, cast_video_window_ms=None, direction_rib=None)
    payload = dict(status="available", map_id="qa-map", round_num=1, generation="qa-generation", revision=0,
        players=[dict(player_id="1", name="Alpha", agent="sova", team="A", team_name="Blue"),
                 dict(player_id="2", name="Bravo", agent="sova", team="B", team_name="Red")],
        positions=[], utility_instances=[], ultimate_timeline=[], ability_observations=observations,
        action_end_ms=4000, attacker_team="A", source=dict(asset_id=evidence["asset_id"]),
        alignment=[dict(kind="live", video_start_ms=1000, video_end_ms=3000, action_start_ms=0, action_end_ms=2000),
                   dict(kind="live", video_start_ms=4000, video_end_ms=6000, action_start_ms=3000, action_end_ms=5000)],
        geometry=dict(map_name="haven", bounds=dict(min=dict(x=0, y=0), max=dict(x=100, y=100)), sites=[], atk_spawn=None, def_spawn=None))
    with tempfile.TemporaryDirectory(prefix="vlr-skill-browser-") as temporary:
        scratch = Path(temporary)
        clip = scratch / "qa.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                        "-i", "color=c=gray:s=320x180:r=30:d=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)], check=True)
        video_bytes = clip.read_bytes()
        def serve_clip(route):
            requested = route.request.headers.get("range")
            if requested and requested.startswith("bytes="):
                first, last = requested[6:].split("-", 1)
                start, end = int(first or "0"), int(last or str(len(video_bytes) - 1))
                route.fulfill(status=206, body=video_bytes[start:end + 1], content_type="video/mp4",
                    headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{len(video_bytes)}"})
            else:
                route.fulfill(body=video_bytes, content_type="video/mp4", headers={"Accept-Ranges": "bytes"})
        html = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1"/></head><body><div id="root"></div><script type="module">
import RefreshRuntime from '/@react-refresh';RefreshRuntime.injectIntoGlobalHook(window);window.$RefreshReg$=()=>{};window.$RefreshSig$=()=>type=>type;window.__vite_plugin_react_preamble_installed__=true;
const React=(await import('/node_modules/.vite/deps/react.js')).default;
const {createRoot}=(await import('/node_modules/.vite/deps/react-dom_client.js')).default;
await import('/src/index.css');await import('/src/fieldwork.css');await import('/src/views/EnrichmentPanel.css');
const {ThemeProvider,useTheme}=await import('/src/lib/theme.tsx');const {EnrichmentSkills}=await import('/src/views/EnrichmentSkills.tsx');
const data=await (await fetch('/__skills_fixture_data')).json();
function App(){const [time,setTime]=React.useState(.5);const theme=useTheme();window.qaSetTime=setTime;window.qaTheme=theme.setPreference;return React.createElement('main',{className:'ve-panel',style:{margin:'12px'}},React.createElement('output',{'aria-label':'shared cursor'},time),React.createElement(EnrichmentSkills,{data,time,onTime:setTime}));}
createRoot(document.getElementById('root')).render(React.createElement(ThemeProvider,null,React.createElement(App)));
</script></body></html>"""
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, **({"channel": channel} if channel else {}))
            page = browser.new_page(viewport=dict(width=1280, height=1000))
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("**/__skills_fixture?*", lambda route: route.fulfill(body=html, content_type="text/html"))
            page.route("**/__skills_fixture_data", lambda route: route.fulfill(json=payload))
            page.route("**/api/enrichment/assets/qa-synthetic-clip", serve_clip)
            page.goto(base.rstrip("/") + "/__skills_fixture?skill=skill-0", wait_until="networkidle")
            detail = page.get_by_label("技能空间证据详情", exact=True)
            try:
                expect(detail).to_be_visible(timeout=15000)
            except AssertionError:
                raise AssertionError(dict(errors=errors, body=page.locator("body").inner_text()[:1000]))
            expect(page.locator(".ve-ability-item")).to_have_count(12)
            expect(page.get_by_text("视觉候选，尚未确定属于此技能", exact=False)).to_be_visible()
            assert page.locator(".ve-ability-visual circle").first.get_attribute("cx") == "13"
            assert page.locator(".ve-ability-visual circle").first.get_attribute("cy") == "87"
            assert page.locator(".ve-ability-visual polyline").get_attribute("points") == "13,87 16,84 18,82"
            source_video = page.locator(".ve-ability-evidence video")
            page.wait_for_function("()=>{const v=document.querySelector('.ve-ability-evidence video');return v && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-1.5)<.02;}")
            before = source_video.evaluate("el=>el.currentTime")
            page.get_by_label("技能证据下一原生帧").click()
            try:
                page.wait_for_function("before=>Math.abs(document.querySelector('.ve-ability-evidence video').currentTime-before-1/30)<.015", arg=before, timeout=5000)
            except Exception:
                raise AssertionError(dict(before=before, actual=source_video.evaluate("el=>({time:el.currentTime,seeking:el.seeking,ready:el.readyState})"), cursor=page.get_by_label("shared cursor").inner_text(), errors=errors))
            assert abs(float(page.get_by_label("shared cursor").inner_text()) - .533333333) < .002
            page.evaluate("window.qaSetTime(1.2)")
            page.wait_for_function("()=>Math.abs(document.querySelector('.ve-ability-evidence video').currentTime-2.2)<.02")
            page.evaluate("window.qaSetTime(2.5)")
            assert abs(source_video.evaluate("el=>el.currentTime") - 2.2) < .02
            page.get_by_label("空间采样 3，视频 1.700 s", exact=True).click()
            page.wait_for_function("()=>Math.abs(document.querySelector('.ve-ability-evidence video').currentTime-1.7)<.02")
            source_video.evaluate("el=>{el.currentTime=1.8;}")
            page.wait_for_function("()=>Math.abs(Number(document.querySelector('[aria-label=\"shared cursor\"]').textContent)-.8)<.002")
            page.get_by_label("技能空间结果筛选").select_option("candidate")
            expect(page.locator(".ve-ability-item")).to_have_count(1)
            page.get_by_label("技能空间结果筛选").select_option("unknown")
            expect(page.locator(".ve-ability-item")).to_have_count(1)
            page.locator(".ve-ability-item").click()
            expect(page.get_by_text("该记录没有可定位的原视频证据，未生成虚构的视频时间。")).to_be_visible()
            expect(source_video).to_have_count(0)
            page.get_by_label("技能空间结果筛选").select_option("")
            page.get_by_role("button", name="下一页技能", exact=True).click()
            expect(page.locator(".ve-ability-item")).to_have_count(6)
            page.get_by_label("技能选手筛选").select_option("1")
            expect(page.locator(".ve-ability-item")).to_have_count(9)
            page.get_by_label("技能选手筛选").select_option("")
            page.locator(".ve-ability-item").first.click()
            assert "skill=skill-0" in page.get_by_role("link", name="此技能深链接").get_attribute("href")
            for theme in ["light", "dark"]:
                page.evaluate("theme=>window.qaTheme(theme)", theme)
                expect(page.locator("html")).to_have_attribute("data-theme", theme)
                for width in [1280, 390]:
                    page.set_viewport_size(dict(width=width, height=1000))
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), f"Overflow at {theme} {width}"
                    expect(detail).to_be_visible()
            assert not errors, errors
            browser.close()
    return dict(fixture="synthetic; UI interaction only, not recognition accuracy", passed=[
        "deep-linked detail", "plot coordinates unchanged", "ambiguous association label", "native frame evidence seek",
        "shared cursor sync", "paused video scrub sync", "unknown alignment gap", "sample evidence seek", "result and player filters",
        "pagination", "missing video state", "light/dark themes", "390px no horizontal overflow"], errors=errors)


def run_live(base: str, map_id: str, round_num: int, channel: str | None = None) -> dict:
    """Read real API data and source media. Does not write labels or modify artifacts."""
    with urlopen(f"{base.rstrip('/')}/api/maps/{map_id}/rounds/{round_num}/enrichment", timeout=60) as response:
        data = json.load(response)
    observations = data.get("ability_observations", [])
    selected = next((row for row in observations if row.get("visual_spatial") and row.get("evidence") and row.get("cast_video_ms") is not None),
                    next((row for row in observations if row.get("evidence") and row.get("cast_video_ms") is not None and row["cast_action_ms"] >= 0), None))
    assert selected, {"map_id": map_id, "round_num": round_num, "stage": data.get("coverage", {}).get("skills_stage")}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, **({"channel": channel} if channel else {}))
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        url = f"{base.rstrip('/')}/?view=replay&map={map_id}&round={round_num}&event_t={selected['cast_action_ms']/1000}&skill={selected['id']}"
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        detail = page.get_by_label("技能空间证据详情", exact=True)
        expect(detail).to_be_visible(timeout=60000)
        assert selected["ability_id"] in detail.inner_text()
        source_video = detail.locator(".ve-ability-evidence video")
        page.wait_for_function("()=>{const v=document.querySelector('.ve-ability-evidence video');return v && v.readyState>=2 && !v.seeking;}", timeout=60000)
        evidence = selected.get("visual_spatial", [{}])[0].get("evidence", selected["evidence"])[0] if selected.get("visual_spatial") else selected["evidence"][0]
        before = source_video.evaluate("el=>el.currentTime")
        assert abs(before - evidence["video_ms"] / 1000) < .1, {"actual": before, "target": evidence["video_ms"] / 1000}
        page.get_by_label("技能证据下一原生帧").click()
        page.wait_for_function("args=>Math.abs(document.querySelector('.ve-ability-evidence video').currentTime-args.target)<.02",
                               arg=dict(target=before + evidence["frame_ms"] / 1000), timeout=10000)
        spatial_checks = []
        tracks = selected.get("visual_spatial", [])
        if tracks:
            expect(detail.locator(".ve-spatial-tabs button")).to_have_count(len(tracks))
            for index, track in enumerate(tracks):
                detail.locator(".ve-spatial-tabs button").nth(index).click()
                points = detail.locator(".ve-ability-visual circle")
                expect(points).to_have_count(len(track["samples"]))
                for i, sample in enumerate(track["samples"]):
                    assert abs(float(points.nth(i).get_attribute("cx")) - sample["point"][0]) < 1e-8
                    assert abs(float(points.nth(i).get_attribute("cy")) - sample["point"][1]) < 1e-8
                assert detail.locator(".ve-ability-visual.is-ambiguous").count() == (1 if track["association"]["status"] in ("ambiguous", "unknown") else 0)
                points.last.focus()
                points.last.press("Enter")
                page.wait_for_function("target=>Math.abs(document.querySelector('.ve-ability-evidence video').currentTime-target)<.02",
                                       arg=track["samples"][-1]["video_ms"] / 1000, timeout=10000)
                if track["kind"] == "path":
                    assert len(detail.locator(".ve-ability-visual polyline").get_attribute("points").split()) == len(track["samples"])
                spatial_checks.append(dict(id=track["id"], samples=len(track["samples"]), association=track["association"]["status"],
                    exact_plot_coordinates=True, sample_seek=True, isolated_fragment=True))
        assert page.locator(".ve-ability-item").count() <= 12
        page.reload(wait_until="domcontentloaded")
        expect(detail).to_be_visible(timeout=60000)
        if tracks:
            expect(detail.locator(".ve-ability-visual circle")).to_have_count(len(tracks[0]["samples"]))
        page.set_viewport_size(dict(width=390, height=900))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        assert not errors, errors
        browser.close()
    return dict(source="live replay API and source video; interaction validation only", map_id=map_id, round_num=round_num,
                skill_id=selected["id"], ability_id=selected["ability_id"], visual_spatial=len(selected.get("visual_spatial", [])),
                spatial_checks=spatial_checks,
                observations=len(observations), passed=["real deep link", "source video seek", "native frame step", "deep link refresh", "390px layout"], errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:5173")
    parser.add_argument("--channel", help="Use an installed browser, e.g. msedge")
    parser.add_argument("--live-map", help="Validate a real API round without synthetic routing")
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    result = run_live(args.base, args.live_map, args.round, args.channel) if args.live_map else run(args.base, args.channel)
    print(json.dumps(result, ensure_ascii=False, indent=2))
