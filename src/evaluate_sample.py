"""Quick real model evaluation of the four supplied, deliberately selected images."""
from pathlib import Path
import argparse,json
import cv2
from ultralytics import YOLO
from common import dump
from dataset_audit import load_labels
from evaluation import predict,score
from classical_baseline import classical

def main():
 root=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=root/'sample_evaluation');a=p.parse_args()
 settings=json.loads((root/'results/locked_settings.json').read_text());items=[]
 for f in sorted((root/'sample_data/test/images').glob('*')):
  im=cv2.imread(str(f));h,w=im.shape[:2];gt,_=load_labels(root/'sample_data/test/labels'/f.with_suffix('.txt').name,w,h);items.append({'name':f.name,'file':str(f),'width':w,'height':h,'gt':gt})
 y=predict(YOLO(str(root/'model/best.pt')),items,settings['yolo']['nms_iou']);c={x['name']:classical(x,settings['classical']) for x in items}
 cm,_=score(items,c,False);ym,_=score(items,y,False,threshold=settings['yolo']['confidence']);am,_=score(items,y,True,threshold=settings['yolo']['confidence'])
 data={'images':len(items),'purpose':'quick execution check on selected examples, not a benchmark','classical_localization':cm,'yolo_localization':ym,'yolo_class_aware':am};dump(a.output/'metrics.json',data);print(json.dumps(data,indent=2))
if __name__=='__main__':main()
