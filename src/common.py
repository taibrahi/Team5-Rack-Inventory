from pathlib import Path
import csv,json,hashlib
NAMES=['Closed Unit', 'Empty', 'Firewall', 'Gateway', 'PDU', 'PSU', 'Patch Panel', 'Router', 'Server', 'Storage Unit', 'Switch', 'UPS']


def dump(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False))

def table(path,rows,fields=None):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def iou(a,b):
 x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3]);inter=max(0,x2-x1)*max(0,y2-y1)
 return inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def nms(preds,threshold=.5):
 keep=[]
 for b in sorted(preds,key=lambda b:b[5],reverse=True):
  if all(iou(b[1:5],q[1:5])<=threshold for q in keep):keep.append(b)
 return keep
