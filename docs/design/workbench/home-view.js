(function () {
  'use strict';

  const arrow = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const diagonal = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 18 18 6M6 6h12v12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const escape = (value) => String(value == null ? '' : value).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const teams = ['Wolves Esports', 'Titan Esports Club', 'Trace Esports', 'JD Gaming'];
  const maps = ['sunset', 'haven'];
  const title = (value) => value.charAt(0).toUpperCase() + value.slice(1);

  function render(state) {
    const selectedTeam = state.team || 'Wolves Esports';
    const teamOptions = teams.includes(selectedTeam) ? teams : [selectedTeam, ...teams];
    const selectedMap = maps.includes(state.map) ? state.map : 'sunset';
    const mode = state.mode === 'self' ? 'self' : 'scout';
    return `<div class="hv-home">
      <header class="hv-heading">
        <div>
          <p class="hv-eyebrow">THE RESEARCH DESK <span>/</span> 研究起点</p>
          <h1>战队研究室</h1>
          <p class="hv-intro">围绕一支队、一张地图，从观察出发，回到回合验证。</p>
        </div>
        <div class="hv-season"><span class="hv-season-mark" aria-hidden="true">26</span><span>赛季研究空间<small>VCT / CHALLENGERS</small></span></div>
      </header>

      <section class="hv-start" aria-labelledby="hv-start-title">
        <form class="hv-research-form">
          <div class="hv-section-label"><span class="hv-index">01</span><span>建立研究上下文</span></div>
          <h2 id="hv-start-title">开始一项研究</h2>
          <fieldset class="hv-mode-field">
            <legend class="hv-label">这次想解决什么问题？</legend>
            <div class="hv-mode-control">
              <label class="hv-mode-option"><input type="radio" name="research-mode" value="scout" ${mode === 'scout' ? 'checked' : ''}><span><i aria-hidden="true"></i>备战对手</span></label>
              <label class="hv-mode-option"><input type="radio" name="research-mode" value="self" ${mode === 'self' ? 'checked' : ''}><span><i aria-hidden="true"></i>自身复盘</span></label>
            </div>
          </fieldset>
          <div class="hv-input-grid">
            <label class="hv-input-label" for="hv-team"><span>研究战队</span><select id="hv-team" name="research-team">${teamOptions.map((team) => `<option value="${escape(team)}" ${team === selectedTeam ? 'selected' : ''}>${escape(team)}</option>`).join('')}</select></label>
            <label class="hv-input-label" for="hv-map"><span>地图</span><select id="hv-map" name="research-map">${maps.map((map) => `<option value="${map}" ${map === selectedMap ? 'selected' : ''}>${title(map)}</option>`).join('')}</select></label>
          </div>
          <div class="hv-start-actions"><button class="hv-primary" type="submit">进入战队工作台 ${arrow}</button><span class="hv-action-note">在工作台继续选择比赛样本</span></div>
        </form>

        <div class="hv-map-sheet" aria-label="战术地图布局示意，不代表比赛观察">
          <div class="hv-map-sheet-head"><span>FIELD NOTES <i>/</i> 空间研究</span><span class="hv-schematic-label">布局示意</span></div>
          <div class="hv-map-art" aria-hidden="true">
            <img class="hv-map-image" src="assets/${selectedMap}.png" alt="">
            <svg class="hv-map-overlay" viewBox="0 0 460 335" fill="none">
              <path d="M45 244H123V205L192 168H252L309 131H392" stroke="#244e3b" stroke-width="1.3" stroke-dasharray="4 5"/>
              <path d="M80 240 112 240 129 226 143 225" stroke="#648c9c" stroke-width="2" stroke-linecap="round"/>
              <circle cx="123" cy="205" r="23" stroke="#244e3b" stroke-opacity=".35"/>
              <circle cx="123" cy="205" r="5" fill="#244e3b" stroke="#f5f4ee" stroke-width="2"/>
              <circle cx="252" cy="168" r="5" fill="#244e3b" stroke="#f5f4ee" stroke-width="2"/>
              <circle cx="309" cy="131" r="23" fill="#b78354" fill-opacity=".08" stroke="#b78354" stroke-opacity=".5"/>
              <circle cx="309" cy="131" r="5" fill="#b78354" stroke="#f5f4ee" stroke-width="2"/>
              <path d="M123 178V151H67M309 104V74H368" stroke="#788577" stroke-width=".8"/>
              <rect x="35" y="141" width="47" height="20" rx="2" fill="#f5f4ee"/><text x="43" y="155" fill="#48604c" font-size="10" font-family="monospace">01 / B</text>
              <rect x="365" y="64" width="47" height="20" rx="2" fill="#f5f4ee"/><text x="373" y="78" fill="#48604c" font-size="10" font-family="monospace">02 / A</text>
              <path d="M28 37V25H40M420 25H432V37M28 299V311H40M420 311H432V299" stroke="#9da697" stroke-width=".8"/>
            </svg>
          </div>
          <div class="hv-map-footer"><div><span class="hv-map-name">${title(selectedMap)}</span><span class="hv-map-type">2D TACTICAL ATLAS</span></div><span class="hv-map-principle">观察 · 定位 · 验证</span></div>
        </div>
      </section>

      <div class="hv-lower-grid">
        <section class="hv-paths" aria-labelledby="hv-paths-title">
          <div class="hv-section-heading"><h2 id="hv-paths-title">从一个具体问题开始</h2><span>选择工作入口</span></div>
          <button type="button" class="hv-path" data-home-route="spatial"><span class="hv-path-number">02</span><span class="hv-path-copy"><strong>他们如何占据地图？</strong><span>站位热图、存活筛选与阵型</span></span><span class="hv-path-destination">空间观察 ${arrow}</span></button>
          <button type="button" class="hv-path" data-home-route="player"><span class="hv-path-number">03</span><span class="hv-path-copy"><strong>哪些表现值得回到回合核对？</strong><span>事件 WPA、残局与来源回合</span></span><span class="hv-path-destination">选手研究 ${arrow}</span></button>
          <button type="button" class="hv-path" data-home-route="replay"><span class="hv-path-number">04</span><span class="hv-path-copy"><strong>关键变化发生在哪一刻？</strong><span>胜率变化、回合事件与来源回放</span></span><span class="hv-path-destination">回合复盘 ${arrow}</span></button>
        </section>

        <section class="hv-resume" aria-labelledby="hv-resume-title">
          <div class="hv-section-heading"><h2 id="hv-resume-title">继续研究</h2><span class="hv-demo-badge">演示记录</span></div>
          <button type="button" class="hv-resume-item" data-home-resume="spatial"><span class="hv-resume-symbol" aria-hidden="true"><svg viewBox="0 0 36 36" fill="none"><path d="m7 11 8-4 8 4 7-4v21l-7 4-8-4-8 4V11Z" stroke="currentColor" stroke-width="1.2"/><path d="M15 7v21m8-17v21" stroke="currentColor" stroke-width="1.2"/></svg></span><span class="hv-resume-copy"><strong>Sunset · 进攻站位研究</strong><span>Wolves Esports</span><small>空间分析 · 开局阶段</small></span>${diagonal}</button>
          <button type="button" class="hv-resume-item hv-resume-item-secondary" data-home-resume="team"><span class="hv-resume-symbol" aria-hidden="true"><svg viewBox="0 0 36 36" fill="none"><rect x="8" y="5" width="21" height="27" rx="1" stroke="currentColor" stroke-width="1.2"/><path d="M13 12h11m-11 6h11m-11 6h6" stroke="currentColor" stroke-width="1.2"/></svg></span><span class="hv-resume-copy"><strong>Haven · 赛前研究</strong><span>Trace Esports</span><small>战队工作台 · 对手备战</small></span>${diagonal}</button>
          <p class="hv-resume-note">用于演示返回研究的动线；正式版接入保存记录。</p>
        </section>
      </div>

      <footer class="hv-data-footer">
        <div class="hv-data-source"><span class="hv-data-dot" aria-hidden="true"></span><strong>以回合为证据</strong><span>rib.gg 2D 回放 · 2026 赛事样本</span></div>
        <button class="hv-coverage-toggle" type="button" aria-expanded="false" aria-controls="hv-data-details">数据范围与边界 <span aria-hidden="true">+</span></button>
      </footer>
      <section class="hv-data-details" id="hv-data-details" hidden><div><h3>可以观察</h3><p>2D 站位与移动、击杀、下包、技能施放位置，以及经济和存活状态。位置采样约每秒一次。</p></div><div><h3>保留边界</h3><p>数据来自 rib.gg 回放，覆盖以实际下载为准。没有伤害量、爆头率与完整技能范围；规则推断须独立标注。</p></div></section>
    </div>`;
  }

  function bind(root, state, api) {
    const form = root.querySelector('.hv-research-form');
    const getContext = () => ({
      team: form.querySelector('[name="research-team"]').value,
      map: form.querySelector('[name="research-map"]').value,
      mode: form.querySelector('[name="research-mode"]:checked').value
    });
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      api.navigate('team', getContext());
    });
    const mapSelect = form.querySelector('[name="research-map"]');
    mapSelect.addEventListener('change', () => {
      const map = mapSelect.value;
      root.querySelector('.hv-map-image').src = `assets/${map}.png`;
      root.querySelector('.hv-map-name').textContent = title(map);
    });
    root.querySelectorAll('[data-home-route]').forEach((button) => button.addEventListener('click', () => api.navigate(button.dataset.homeRoute, getContext())));
    root.querySelectorAll('[data-home-resume]').forEach((button) => button.addEventListener('click', () => {
      const spatial = button.dataset.homeResume === 'spatial';
      api.navigate(button.dataset.homeResume, {team: spatial ? 'Wolves Esports' : 'Trace Esports', map: spatial ? 'sunset' : 'haven', mode: 'scout', side: 'atk', lastN: '10'});
    }));
    const toggle = root.querySelector('.hv-coverage-toggle');
    toggle.addEventListener('click', () => {
      const expanded = toggle.getAttribute('aria-expanded') === 'true';
      toggle.setAttribute('aria-expanded', String(!expanded));
      toggle.querySelector('span').textContent = expanded ? '+' : '−';
      root.querySelector('#hv-data-details').hidden = expanded;
    });
  }

  window.HomeView = { render, bind };
}());
