"""Run the saved detector on new rack photographs and export counts and boxes."""
from pathlib import Path
import argparse,json
import cv2
from ultralytics import YOLO
from complete_project import predict,export_inventory

def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,default=Path(__file__).resolve().parents[1]/'model/best.pt');p.add_argument('--settings',type=Path,default=Path(__file__).resolve().parents[1]/'results/locked_settings.json');a=p.parse_args()
 if a.output.exists() and any(a.output.iterdir()):p.error('Choose an empty output directory to preserve previous results.')
 fs=[a.source] if a.source.is_file() else sorted(x for x in a.source.iterdir() if x.suffix.lower() in ['.jpg','.jpeg','.png','.webp','.bmp'])
 items=[]
 for f in fs:
  im=cv2.imread(str(f))
  if im is None:p.error(f'Cannot read image: {f}')
  h,w=im.shape[:2];items.append({'file':str(f),'name':f.name,'width':w,'height':h,'gt':[]})
 settings=json.loads(a.settings.read_text())['yolo'];model=YOLO(str(a.checkpoint));pred=predict(model,items,settings['nms_iou']);export_inventory(items,pred,settings['confidence'],a.output)
 print(f'Wrote annotated images, detections.csv, inventory_counts.csv and inventory.json for {len(items)} images to {a.output}')
if __name__=='__main__':main()
