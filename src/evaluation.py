from common import iou


def score(items,pred,class_aware=False,class_id=None,threshold=0):
 tp=fp=fn=0;per=[]
 for a in items:
  gt=[g for g in a['gt'] if class_id is None or g[0]==class_id];used=set();itp=ifp=0
  ps=[p for p in pred[a['name']] if p[5]>=threshold and (class_id is None or p[0]==class_id)]
  for p in sorted(ps,key=lambda x:x[5],reverse=True):
   best=-1;bi=.5-1e-10
   for j,g in enumerate(gt):
    if j in used or (class_aware and p[0]!=g[0]):continue
    v=iou(p[1:5],g[1:5])
    if v>bi:best=j;bi=v
   if best>=0:used.add(best);itp+=1
   else:ifp+=1
  ifn=len(gt)-len(used);tp+=itp;fp+=ifp;fn+=ifn
  per.append({'image':a['name'],'tp':itp,'fp':ifp,'fn':ifn,'ground_truth':len(gt),'predictions':len(ps)})
 p=tp/(tp+fp) if tp+fp else None;r=tp/(tp+fn) if tp+fn else None
 f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
 return {'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':f},per

def predict(model,items,iou_nms):
 result={}
 for a in items:
  rr=model.predict(a['file'],imgsz=640,conf=.001,iou=iou_nms,max_det=300,device='cpu',verbose=False,save=False)[0]
  result[a['name']]=[[int(c),*map(float,xy),float(cf)] for c,xy,cf in zip(rr.boxes.cls.tolist(),rr.boxes.xyxy.tolist(),rr.boxes.conf.tolist())]
 return result
