"""Apply paired-point landmark controls without changing frozen packet data."""
import json
from pathlib import Path
from . import trajectory_stage0 as stage

def apply(batch):
    batch=Path(batch).resolve()
    script=Path(__file__).with_suffix('.js').read_text(encoding='utf-8')
    changed=[]
    for page in stage.read(batch/'pages.json'):
        if page.get('kind')!='landmark': continue
        path=stage.contained(batch,page['path'])
        text=path.read_text(encoding='utf-8')
        start='// BEGIN LANDMARK PAIRED UI'
        end='// END LANDMARK PAIRED UI'
        if start in text:
            lo=text.index(start); hi=text.index(end,lo)+len(end)
            text=text[:lo]+text[hi:]
        assert '\nload(0);' in text
        text=text.replace('\nload(0);','\n'+start+'\n'+script+'\n'+end+'\nload(0);')
        path.write_text(text,encoding='utf-8');changed.append(str(path))
    return changed

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True)
    print(json.dumps(apply(p.parse_args().batch),ensure_ascii=False))
