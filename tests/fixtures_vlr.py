"""Minimal HTML fixtures shaped like vlr.gg markup (not full pages)."""

OVERVIEW_FRAGMENT = """
<html><body>
<a class="match-header-event" href="/event/2860/vct-2026-americas-stage-1/playoffs">
  <div><div style="font-weight: 700;">VCT 2026: Americas Stage 1</div>
  <div class="match-header-event-series">Playoffs: Lower Round 2</div></div>
</a>
<div class="match-header-date">
  <div class="moment-tz-convert" data-utc-ts="2026-05-17 17:00:00">Monday</div>
  <div style="font-style: italic;">Patch 12.08</div>
</div>
<div class="wf-title-med">Alpha</div>
<div class="wf-title-med">Beta</div>
<div class="match-header-vs-score">
  <div class="sp-hide">
    <span class="match-header-vs-score-loser">0</span>
    <span class="match-header-vs-score-colon">:</span>
    <span class="match-header-vs-score-winner">2</span>
  </div>
</div>
<div class="match-header-note">Beta ban Split; Alpha pick Haven; Ascent remains</div>

<div class="vm-stats-game" data-game-id="1001">
  <div class="map">Haven PICK 30:00</div>
  <div class="score">10</div><div class="score">13</div>
  <div class="ovw-table">
    <div class="ovw-row">
      <div class="ovw-cell mod-player">
        <div class="ovw-player">
          <a href="/player/42/alice">
            <div class="ovw-player-name">alice</div>
            <div class="ovw-player-tag">ALP</div>
          </a>
        </div>
        <div class="ovw-agents"><img alt="jett" title="Jett" /></div>
      </div>
      <div class="ovw-cell" data-col="rating2">
        <span class="stats-sq">
          <span class="side mod-both">9.99</span>
          <span class="side mod-t">9.99</span>
          <span class="side mod-ct">9.99</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="acs">
        <span class="stats-sq">
          <span class="side mod-both">200</span>
          <span class="side mod-t">180</span>
          <span class="side mod-ct">220</span>
        </span>
      </div>
      <div class="ovw-cell mod-kda">
        <span class="stats-sq mod-kda">
          <span class="ovw-kda-stat" data-col="kills">
            <span class="side mod-both">15</span>
            <span class="side mod-t">7</span>
            <span class="side mod-ct">8</span>
          </span>
          <span class="ovw-kda-stat" data-col="deaths">
            <span class="side mod-both">12</span>
            <span class="side mod-t">6</span>
            <span class="side mod-ct">6</span>
          </span>
          <span class="ovw-kda-stat" data-col="assists">
            <span class="side mod-both">3</span>
            <span class="side mod-t">1</span>
            <span class="side mod-ct">2</span>
          </span>
        </span>
      </div>
      <div class="ovw-cell" data-col="kd-diff">
        <span class="stats-sq">
          <span class="side mod-both">+3</span>
          <span class="side mod-t">+1</span>
          <span class="side mod-ct">+2</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="kast">
        <span class="stats-sq">
          <span class="side mod-both">70%</span>
          <span class="side mod-t">60%</span>
          <span class="side mod-ct">80%</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="adr">
        <span class="stats-sq">
          <span class="side mod-both">140</span>
          <span class="side mod-t">130</span>
          <span class="side mod-ct">150</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="hsp">
        <span class="stats-sq">
          <span class="side mod-both">25%</span>
          <span class="side mod-t">20%</span>
          <span class="side mod-ct">30%</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="fb">
        <span class="stats-sq">
          <span class="side mod-both">2</span>
          <span class="side mod-t">1</span>
          <span class="side mod-ct">1</span>
        </span>
      </div>
      <div class="ovw-cell" data-col="fd">
        <span class="stats-sq">
          <span class="side mod-both">1</span>
          <span class="side mod-t">0</span>
          <span class="side mod-ct">1</span>
        </span>
      </div>
    </div>
  </div>
</div>

<div class="vm-stats-game" data-game-id="1002">
  <div class="map">Ascent</div>
  Stats from this map are not available yet
</div>
</body></html>
"""

# Classic table layout with data-col hs/fk as described in the plan
OVERVIEW_TABLE_FRAGMENT = """
<html><body>
<div class="wf-title-med">Alpha</div><div class="wf-title-med">Beta</div>
<div class="vm-stats-game" data-game-id="2001">
  <div class="map">Bind</div>
  <table>
    <tr>
      <td><a href="/player/7/bob">bob</a><span class="mod-team">BET</span></td>
      <td data-col="rating2">
        <span class="side mod-both">1.0</span>
        <span class="side mod-t">1.0</span>
        <span class="side mod-ct">1.0</span>
      </td>
      <td data-col="acs">
        <span class="side mod-both">111</span>
        <span class="side mod-t">100</span>
        <span class="side mod-ct">122</span>
      </td>
      <td data-col="kills">
        <span class="side mod-both">10</span>
        <span class="side mod-t">4</span>
        <span class="side mod-ct">6</span>
      </td>
      <td data-col="hs">
        <span class="side mod-both">40%</span>
        <span class="side mod-t">35%</span>
        <span class="side mod-ct">45%</span>
      </td>
      <td data-col="fk">
        <span class="side mod-both">3</span>
        <span class="side mod-t">2</span>
        <span class="side mod-ct">1</span>
      </td>
    </tr>
  </table>
</div>
</body></html>
"""

PERFORMANCE_FRAGMENT = """
<html><body>
<div class="vm-stats-game" data-game-id="1001">
  <table class="wf-table-inset mod-adv-stats">
    <tr>
      <th></th><th></th>
      <th>2K</th><th>3K</th><th>4K</th><th>5K</th>
      <th>1v1</th><th>1v2</th><th>1v3</th><th>1v4</th><th>1v5</th>
      <th>ECON</th><th>PL</th><th>DE</th>
    </tr>
    <tr>
      <td><div class="team">alice<div class="team-tag">ALP</div></div></td>
      <td></td>
      <td>2 Round 3</td><td></td><td></td><td></td>
      <td>1</td><td></td><td></td><td></td><td></td>
      <td>55</td><td>2</td><td>1</td>
    </tr>
  </table>
  <div class="mod-active" data-matrix="normal">All Kills</div>
  <table class="wf-table-inset mod-matrix mod-normal">
    <tr>
      <td></td>
      <td><div class="team">carol<div class="team-tag">BET</div></div></td>
    </tr>
    <tr>
      <td><div class="team">alice<div class="team-tag">ALP</div></div></td>
      <td>
        <div class="stats-sq">4</div>
        <div class="stats-sq mod-dark">1</div>
        <div class="stats-sq">+3</div>
      </td>
    </tr>
  </table>
</div>
</body></html>
"""

ECONOMY_FRAGMENT = """
<html><body>
<div class="vm-stats-game" data-game-id="1001">
  <table class="wf-table-inset mod-econ">
    <tr>
      <th></th><th>Pistol Won</th><th>Eco (won)</th><th>$ (won)</th>
      <th>$$ (won)</th><th>$$$ (won)</th>
    </tr>
    <tr>
      <td><div class="team">ALP</div></td>
      <td><div class="stats-sq">1</div></td>
      <td><div class="stats-sq">2 (1)</div></td>
      <td><div class="stats-sq">0 (0)</div></td>
      <td><div class="stats-sq">3 (2)</div></td>
      <td><div class="stats-sq">10 (8)</div></td>
    </tr>
    <tr>
      <td><div class="team">BET</div></td>
      <td><div class="stats-sq">1</div></td>
      <td><div class="stats-sq">1 (0)</div></td>
      <td><div class="stats-sq">1 (1)</div></td>
      <td><div class="stats-sq">2 (1)</div></td>
      <td><div class="stats-sq">11 (9)</div></td>
    </tr>
  </table>
  <table class="wf-table-inset mod-econ">
    <tr>
      <td>
        <div class="label">(BANK)</div>
        <div class="team">ALP</div>
        <div class="team">BET</div>
        <div class="label">(BANK)</div>
      </td>
      <td>
        <div class="round-num">1</div>
        <div class="bank">0.3k</div>
        <div class="rnd-sq mod-win mod-t" title="3750"></div>
        <div class="rnd-sq mod-ct" title="3950"></div>
        <div class="bank">0.1k</div>
      </td>
      <td>
        <div class="round-num">2</div>
        <div class="bank">6.3k</div>
        <div class="rnd-sq mod-win mod-t" title="12800">$$</div>
        <div class="rnd-sq" title="1800"></div>
        <div class="bank">8.7k</div>
      </td>
    </tr>
  </table>
</div>
</body></html>
"""
