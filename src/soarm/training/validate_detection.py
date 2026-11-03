"""Check YOLO labels, image sizes, class presence and grouped split isolation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from soarm.training.common import ROOT
from PIL import Image
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
m=json.loads((a.root/'manifest.json').read_text());seen={};counts={};hashes={}
for sample in m['samples']:
    idx,cam,split=sample['scene'],sample['camera'],sample['split']
    assert seen.setdefault(idx,split)==split,'Scene split leakage'
    name=f'{idx:05d}_{cam}'
    img=a.root/'images'/split/(name+'.jpg');label=a.root/'labels'/split/(name+'.txt')
    with Image.open(img) as im:assert list(im.size)==m['image_size']
    for row in label.read_text().splitlines():
        cls,x,y,w,h=map(float,row.split());assert cls in [0,1] and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1
        assert x-w/2>=-1e-6 and x+w/2<=1+1e-6 and y-h/2>=-1e-6 and y+h/2<=1+1e-6
        counts[(split,int(cls))]=counts.get((split,int(cls)),0)+1
    digest=hashlib.sha256(img.read_bytes()).hexdigest()
    if digest in hashes:assert hashes[digest]==split,'Exact image duplicate crosses splits'
    hashes[digest]=split
assert len(m['samples'])==m['images']
assert len(list((a.root/'images').glob('*/*.jpg')))==m['images']
assert len(list((a.root/'labels').glob('*/*.txt')))==m['images']
for split in ['train','val','test']:
    for cls in [0,1]:assert counts.get((split,cls),0)>0
report={'manifest_sha256':hashlib.sha256((a.root/'manifest.json').read_bytes()).hexdigest(),'valid':True,'images':m['images'],'scenes':len(seen),'counts':{str(k):v for k,v in counts.items()},'scene_split_leakage':False,'image_duplicate_split_leakage':False}
(a.root/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
