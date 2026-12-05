from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np
from common import NAMES,sha,table,dump


def load_labels(p,w,h):
 boxes=[];errors=[];seen=set()
 for k,line in enumerate(p.read_text().splitlines(),1):
  if not line.strip():continue
  try:
   v=list(map(float,line.split()));assert len(v)==5
   c,x,y,bw,bh=v;assert c==int(c) and 0<=c<len(NAMES)
   assert all(np.isfinite(v)) and bw>0 and bh>0
   if tuple(v) in seen:
    errors.append({'line':k,'value':line,'kind':'duplicate_annotation_removed'});continue
   seen.add(tuple(v))
   assert -1e-6<=x-bw/2<=x+bw/2<=1.000001 and -1e-6<=y-bh/2<=y+bh/2<=1.000001
   boxes.append([int(c),(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
  except Exception:errors.append({'line':k,'value':line})
 return boxes,errors

def audit(data,out):
 records=[];errors=[];support=defaultdict(Counter);items={};hashes=defaultdict(list)
 for split in ['train','valid','test']:
  items[split]=[]
  for f in sorted((data/split/'images').glob('*')):
   if f.suffix.lower() not in ['.jpg','.jpeg','.png','.webp','.bmp','.avif']:continue
   im=cv2.imread(str(f));lab=data/split/'labels'/f.with_suffix('.txt').name
   if im is None:errors.append({'image':f.name,'error':'unreadable'});continue
   h,w=im.shape[:2]
   if not lab.exists():errors.append({'image':f.name,'error':'missing_label'});continue
   boxes,err=load_labels(lab,w,h)
   errors.extend({'image':f.name,'error':'invalid_label',**e} for e in err)
   for b in boxes:support[split][NAMES[b[0]]]+=1
   gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);tiny=cv2.resize(gray,(9,8));bits=tiny[:,1:]>tiny[:,:-1]
   dh=int.from_bytes(np.packbits(bits).tobytes(),'big');digest=sha(f)
   row={'split':split,'image':f.name,'width':w,'height':h,'instances':len(boxes),'sha256':digest,'dhash':f'{dh:016x}','rack_group':'UNVERIFIED'}
   records.append(row);hashes[digest].append(row)
   items[split].append({'file':str(f),'name':f.name,'gt':boxes,'width':w,'height':h,'dhash':dh})
 exact=[x for x in hashes.values() if len(x)>1]
 near=[]
 allitems=[(s,x) for s,a in items.items() for x in a]
 for i,(s,a) in enumerate(allitems):
  for t,b in allitems[i+1:]:
   if s==t:continue
   dist=(a['dhash']^b['dhash']).bit_count()
   if dist<=4:near.append({'split_a':s,'image_a':a['name'],'split_b':t,'image_b':b['name'],'dhash_distance':dist,'status':'candidate_requires_visual_confirmation'})
 counts=[{'split':s,'class_id':i,'class':n,'instances':support[s][n]} for s in items for i,n in enumerate(NAMES)]
 table(out/'dataset_manifest.csv',records);table(out/'class_support.csv',counts)
 dump(out/'audit.json',{'counts':{s:len(a) for s,a in items.items()},'label_errors':errors,'exact_duplicate_groups':exact,'cross_split_near_duplicate_candidates':near,'rack_group_independence':'not established; image filenames do not establish physical rack identity','annotation_quality':'machine checks only; manual review required'})
 # A reproducible train/validation sample for the planned manual label inspection.
 rng=np.random.default_rng(42);pool=items['train']+items['valid'];ids=rng.choice(len(pool),20,replace=False)
 review=[]
 for i,k in enumerate(ids,1):
  a=pool[k];im=cv2.imread(a['file'])
  for c,x1,y1,x2,y2 in a['gt']:
   cv2.rectangle(im,(int(x1),int(y1)),(int(x2),int(y2)),(0,200,0),2);cv2.putText(im,NAMES[c],(int(x1),max(15,int(y1))),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,200,0),1)
  dest=out/'label_review'/f'{i:02d}_{a["name"]}';dest.parent.mkdir(exist_ok=True);cv2.imwrite(str(dest),im)
  review.append({'image':a['name'],'reviewed_by_student':'','boxes_correct':'','class_labels_correct':'','notes':''})
 table(out/'manual_label_review.csv',review)
 return items
