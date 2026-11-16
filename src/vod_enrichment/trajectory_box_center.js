// Geometry-only input helper: uses the user's box, never model predictions.
(() => {
  if (packet.review_mode !== 'trajectory_reference' || packet.kind === 'landmark' ||
      document.getElementById('useBoxCenter')) return;

  document.querySelector('details').innerHTML = '<summary>标注标准与操作说明</summary><p>紧贴头像的圆形主体画框，页面会自动计算并标出框中心；不要把长视野扇形或方向箭头包进框。调整框会同步更新圆心，手动改坐标后停止联动。遮挡导致圆心不可判时请取消“圆心可判定”。身份与生命状态无法判断时保留未知，整张图仍须由你确认后保存。</p>';
  $('refCenter').parentElement.lastChild.textContent = ' 圆心可判定（不可判时取消）';
  const controls = document.createElement('div');
  controls.className = 'bar';
  controls.innerHTML = '<button id="useBoxCenter" type="button">用当前框计算圆心</button><label><input id="followBoxCenter" type="checkbox"> 随框自动更新圆心</label>';
  $('refCenter').parentElement.before(controls);
  const hint = document.createElement('p');
  hint.className = 'muted';
  hint.textContent = '新画头像框后自动填入坐标。粉色点为圆心；已有框可点击上方按钮计算，坐标也可手动微调。';
  controls.after(hint);

  function selectedAnnotation() { return current().annotations[selected]; }
  function midpoint(annotation) {
    const box = annotation?.box;
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite) ||
        box[2] <= box[0] || box[3] <= box[1]) return false;
    annotation.center_px = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
    annotation.center_readable = true;
    annotation.center_method = 'human_box_midpoint';
    return true;
  }
  function syncLinkedCenters() {
    current().annotations.forEach(annotation => {
      if (annotation.center_method === 'human_box_midpoint') midpoint(annotation);
    });
  }

  const originalRender = render;
  render = function() {
    originalRender();
    const annotation = selectedAnnotation();
    $('useBoxCenter').disabled = !annotation;
    $('followBoxCenter').disabled = !annotation;
    $('followBoxCenter').checked = annotation?.center_method === 'human_box_midpoint';
    // The existing center dot must not intercept box dragging or corner handles.
    document.querySelectorAll('#canvas circle').forEach(dot => {
      dot.style.pointerEvents = 'none';
    });
  };
  const originalChanged = changed;
  changed = function() {
    syncLinkedCenters();
    originalChanged();
  };

  $('useBoxCenter').onclick = () => {
    const annotation = selectedAnnotation();
    if (!annotation) return message('先画出或选中一个头像框。');
    checkpoint();
    if (!midpoint(annotation)) return message('请先画出有效的头像框。');
    changed();
    render();
    message('圆心已由框中心填入，可调整框或手动微调；仍需确认本张结论。');
  };
  $('followBoxCenter').onchange = () => {
    const annotation = selectedAnnotation();
    if (!annotation) return;
    checkpoint();
    if ($('followBoxCenter').checked) midpoint(annotation);
    else annotation.center_method = 'manual';
    changed();
    render();
  };
  // Editing coordinates or declaring an unreadable center is an explicit override.
  for (const id of ['refCenter', 'refX', 'refY']) {
    $(id).onchange = () => {
      const annotation = selectedAnnotation();
      if (!annotation) return;
      checkpoint();
      annotation.center_method = 'manual';
      annotation.center_readable = $('refCenter').checked;
      annotation.center_px = annotation.center_readable && $('refX').value !== '' && $('refY').value !== ''
        ? [Number($('refX').value), Number($('refY').value)] : null;
      changed();
      render();
    };
  }
  const originalPointerMove = $('canvas').onpointermove;
  $('canvas').onpointermove = event => {
    originalPointerMove(event);
    const annotation = selectedAnnotation();
    if (drag?.moved && annotation?.center_method === 'human_box_midpoint') {
      midpoint(annotation);
      render();
    }
  };
  const originalPointerUp = $('canvas').onpointerup;
  $('canvas').onpointerup = event => {
    const annotation = selectedAnnotation();
    if (drag?.add && drag.moved && annotation &&
        annotation.box[2] - annotation.box[0] >= 1 &&
        annotation.box[3] - annotation.box[1] >= 1) midpoint(annotation);
    originalPointerUp(event);
  };
  render();
})();
