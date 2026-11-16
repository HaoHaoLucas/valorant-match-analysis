"""Verify user-drawn regions through actual browser interactions and live API."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright,expect

BASE='http://127.0.0.1:5174/'
OUT=Path(__file__).resolve().parents[2]/'docs/design/custom-region-screenshots'
OUT.mkdir(parents=True,exist_ok=True)
expect.set_options(timeout=120000)
with sync_playwright() as p:
    browser=p.chromium.launch()
    context=browser.new_context(viewport={'width':1440,'height':1000},has_touch=True)
    page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    def goto(map='lotus',panel='tempo'):
        page.goto(BASE+f'?view=team&team=Team%20Heretics&map={map}&last_n=10&panel={panel}&space_mode=combat')
        expect(page.locator('.cr-toolbar')).to_be_visible()
    def editor():
        page.get_by_role('button',name='框选并命名区域',exact=True).click();expect(page.locator('.cr-dialog[open]')).to_be_visible()
    def draw(a,b):
        box=page.locator('.cr-draw').bounding_box()
        page.mouse.move(box['x']+a[0]*box['width'],box['y']+a[1]*box['height']);page.mouse.down()
        page.mouse.move(box['x']+b[0]*box['width'],box['y']+b[1]*box['height'],steps=8);page.mouse.up()
    goto();editor();draw((.03,.03),(.97,.97))
    page.get_by_label('区域名称',exact=True).fill('全图验证区')
    page.get_by_role('button',name='保存区域',exact=True).click()
    expect(page.get_by_role('status')).to_contain_text('已保存「全图验证区」')
    assert page.locator('.cr-list li').count()==1
    page.keyboard.press('Escape')
    expect(page.get_by_label('区域方案',exact=True)).to_have_value('custom')
    expect(page.locator('.ev-matrix').nth(1).get_by_role('button',name='全图验证区',exact=False).first).to_be_visible()
    before=page.locator('.ev-matrix').nth(1).get_by_role('button',name='全图验证区',exact=False).first.inner_text()
    # Verify save survives page reload and schemes never require refetching events.
    page.reload();expect(page.get_by_label('区域方案',exact=True)).to_have_value('custom')
    expect(page.locator('.ev-matrix').nth(1).get_by_role('button',name='全图验证区',exact=False).first).to_have_text(before)
    editor();page.locator('.cr-list').get_by_role('button',name='调整 / 重命名').click()
    page.get_by_label('区域名称',exact=True).fill('我的进攻区域');page.get_by_role('button',name='保存修改').click();expect(page.get_by_role('status')).to_contain_text('已保存「我的进攻区域」')
    # Overlapping rectangles must remain unresolved; deletion is reversible.
    draw((.03,.03),(.97,.97));page.get_by_label('区域名称',exact=True).fill('重叠区域');page.get_by_role('button',name='保存区域',exact=True).click();expect(page.locator('.cr-list li')).to_have_count(2)
    page.keyboard.press('Escape')
    assert page.locator('.ev-matrix').nth(1).get_by_role('button',name='我的进攻区域',exact=False).count()==0
    expect(page.locator('.ev-matrix').nth(1).get_by_role('button',name='未分区',exact=False).first).to_be_visible()
    editor();page.get_by_role('button',name='删除 重叠区域',exact=True).click();expect(page.locator('.cr-list li')).to_have_count(1)
    page.get_by_role('button',name='撤销删除').click();expect(page.locator('.cr-list li')).to_have_count(2)
    page.get_by_role('button',name='删除 重叠区域',exact=True).click();page.keyboard.press('Escape')
    # Same-origin second tab picks up edits while existing tab is mounted.
    other=context.new_page();other.goto(BASE+'?view=team&team=Team%20Heretics&map=lotus&panel=spatial&space_mode=combat')
    expect(other.get_by_label('区域方案',exact=True)).to_have_value('custom')
    other.get_by_role('button',name='框选并命名区域',exact=True).click();expect(other.locator('.cr-list')).to_contain_text('我的进攻区域');other.keyboard.press('Escape')
    page.get_by_label('区域方案',exact=True).select_option('system');expect(other.get_by_label('区域方案',exact=True)).to_have_value('system')
    page.get_by_label('区域方案',exact=True).select_option('custom');other.close()
    # Map definitions are isolated and an unsaved draft never replaces saved data.
    goto('haven');expect(page.get_by_label('区域方案',exact=True)).to_have_value('system');editor();expect(page.locator('.cr-list li')).to_have_count(0);page.keyboard.press('Escape')
    goto();editor();draw((.2,.2),(.4,.4));page.get_by_label('区域名称',exact=True).fill('未保存区域');page.keyboard.press('Escape');editor();expect(page.locator('.cr-list li')).to_have_count(1)
    for width in [1440,834,390]:
        page.set_viewport_size({'width':width,'height':1000 if width>500 else 844})
        for theme in ['light','dark']:
            # Native dialog blocks background theme interaction; close before switching.
            page.keyboard.press('Escape');page.get_by_label('颜色主题').select_option(theme);editor()
            page.locator('.cr-dialog').evaluate('el=>el.scrollTop=0')
            assert page.evaluate('document.documentElement.scrollWidth')<=width
            assert page.locator('.cr-dialog').evaluate('el=>el.scrollWidth<=el.clientWidth')
            page.screenshot(path=str(OUT/f'editor-{theme}-{width}.png'))
    # Keyboard-only rectangle input provides the same map bounds on mobile.
    page.locator('.cr-coordinates summary').click()
    for label,value in [('左边界','10'),('上边界','10'),('右边界','25'),('下边界','25')]:page.get_by_label(label,exact=True).fill(value)
    page.get_by_label('区域名称',exact=True).fill('键盘区域');page.get_by_role('button',name='保存区域',exact=True).click();expect(page.locator('.cr-list li')).to_have_count(2)
    # A concave polygon persists its actual vertices and can be edited without a bounding-box conversion.
    page.set_viewport_size({'width':1440,'height':1000})
    page.keyboard.press('Escape');editor()
    page.get_by_label('绘制方式',exact=True).select_option('polygon')
    def point(x,y,touch=False):
        page.locator('.cr-draw').scroll_into_view_if_needed()
        box=page.locator('.cr-draw').bounding_box()
        target=(box['x']+x*box['width'],box['y']+y*box['height'])
        if touch:page.touchscreen.tap(*target)
        else:page.mouse.click(*target)
    vertices=[(.1,.1),(.8,.1),(.8,.3),(.3,.3),(.3,.8),(.1,.8)]
    for x,y in vertices:point(x,y)
    page.get_by_label('区域名称',exact=True).fill('L 形通道')
    page.get_by_role('button',name='保存区域',exact=True).click();expect(page.get_by_role('alert')).to_contain_text('请先点击')
    page.get_by_role('button',name='撤销上一点',exact=True).click();expect(page.locator('.cr-vertex')).to_have_count(5)
    point(.1,.8);point(.1,.1)
    expect(page.locator('.cr-tools')).to_contain_text('已闭合')
    page.get_by_role('button',name='保存区域',exact=True).click();expect(page.get_by_role('status')).to_contain_text('已保存「L 形通道」')
    saved=page.evaluate("JSON.parse(localStorage.getItem('fieldwork.regions.v1.lotus')).regions.find(r=>r.name==='L 形通道')")
    assert len(saved['polygon'])==6
    page.keyboard.press('Escape');page.reload();expect(page.locator('.cr-toolbar')).to_be_visible();editor()
    page.locator('.cr-list li').filter(has_text='L 形通道').get_by_role('button',name='调整 / 重命名').click()
    expect(page.get_by_label('绘制方式',exact=True)).to_have_value('polygon');expect(page.locator('.cr-vertex')).to_have_count(6)
    page.locator('.cr-coordinates summary').click();page.get_by_label('顶点 4 X',exact=True).fill('35')
    page.get_by_role('button',name='保存修改',exact=True).click()
    updated=page.evaluate("JSON.parse(localStorage.getItem('fieldwork.regions.v1.lotus')).regions.find(r=>r.name==='L 形通道')")
    assert updated['id']==saved['id'] and updated['polygon'][3][0]==35
    # Crossing edges are refused, with the saved shape left intact.
    page.get_by_role('button',name='重画边界',exact=True).click()
    for x,y in [(.1,.1),(.8,.8),(.1,.8),(.8,.1)]:point(x,y)
    page.get_by_role('button',name='闭合区域',exact=True).click();expect(page.get_by_role('alert')).to_contain_text('边界不能交叉')
    page.get_by_role('button',name='重画边界',exact=True).click()
    # Touch drawing on a phone and explicit close button follow the same contract.
    page.set_viewport_size({'width':390,'height':844})
    for x,y in [(.12,.12),(.85,.2),(.5,.65)]:point(x,y,True)
    page.get_by_role('button',name='闭合区域',exact=True).click()
    page.get_by_label('区域名称',exact=True).fill('触屏三角区');page.get_by_role('button',name='保存区域',exact=True).click()
    expect(page.get_by_role('status')).to_contain_text('已保存「触屏三角区」')
    for width in [1440,390]:
        page.set_viewport_size({'width':width,'height':1000 if width>500 else 844})
        for theme in ['light','dark']:
            page.keyboard.press('Escape');page.get_by_label('颜色主题').select_option(theme);editor()
            page.locator('.cr-list li').filter(has_text='L 形通道').get_by_role('button',name='调整 / 重命名').click()
            page.locator('.cr-dialog').evaluate('el=>el.scrollTop=0')
            assert page.locator('.cr-dialog').evaluate('el=>el.scrollWidth<=el.clientWidth')
            page.screenshot(path=str(OUT/f'polygon-{theme}-{width}.png'))
    # The test browser has isolated storage; user annotations remain untouched.
    assert not errors,errors
    (OUT/'verification.json').write_text(json.dumps({'passed':['draw/save','rename','overlap','delete/undo','reload counts','cross-page and cross-tab sync','per-map isolation','cancel draft','keyboard bounds','six responsive theme screenshots','concave polygon save/reload','close by first point','undo vertex','reject unclosed and crossing edges','edit polygon vertex preserving ID','touchscreen triangle','four polygon theme screenshots'],'errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
    browser.close()
print('Custom region browser workflows passed')
