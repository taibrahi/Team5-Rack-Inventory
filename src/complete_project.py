"""Audit, validation selection and follow-up evaluation. All input paths are CLI arguments."""
from pathlib import Path
import argparse,json,platform,shutil,sys,time
from collections import Counter
import cv2,numpy as np,torch,ultralytics,yaml
from ultralytics import YOLO
from common import NAMES,dump,table,sha,iou
from dataset_audit import audit,load_labels
from classical_baseline import classical
from evaluation import score,predict
from inventory_export import export_inventory

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
 source=args.project;data=source/'rack_devices_yolo';base=source/'runs/detect/runs/rack_inventory/yolov8n_baseline';checkpoint=base/'weights/best.pt'
 originals={str(f):sha(f) for f in [checkpoint,base/'weights/last.pt',base/'args.yaml',base/'results.csv',data/'data.yaml']}
 dump(out/'environment.json',{'python':sys.version,'platform':platform.platform(),'opencv':cv2.__version__,'numpy':np.__version__,'torch':torch.__version__,'ultralytics':ultralytics.__version__,'evaluation_device':'cpu','date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'checkpoint_sha256':sha(checkpoint),'note':'Follow-up evaluation of previously exposed test split; not a new blind test.'})
 items=audit(data,out/'audit');print('AUDIT FINISHED',flush=True)
 configs=[]
 for low,high in [(50,150),(100,200)]:
  for blur in [3,5]:
   for area in [.0005,.002,.005]:
    cfg={'low':low,'high':high,'blur':blur,'min_area':area};pred={a['name']:classical(a,cfg) for a in items['valid']};met,_=score(items['valid'],pred)
    configs.append({'parameters':cfg,'metrics':met})
 selected=max(configs,key=lambda x:x['metrics']['f1'] or 0);dump(out/'classical_validation_search.json',{'selection':'maximum class-agnostic validation F1 at IoU >= 0.5','trials':configs,'selected':selected});print('CLASSICAL TUNING FINISHED',selected,flush=True)
 model=YOLO(str(checkpoint));trials=[];caches={}
 for ni in [.45,.6]:
  vp=predict(model,items['valid'],ni);caches[ni]=vp
  for cf in [.1,.25,.5]:
   met,_=score(items['valid'],vp,True,threshold=cf);trials.append({'confidence':cf,'nms_iou':ni,'metrics':met})
 chosen=max(trials,key=lambda x:x['metrics']['f1'] or 0);dump(out/'yolo_validation_search.json',{'selection':'maximum class-aware validation micro F1 at matching IoU >= 0.5','trials':trials,'selected':chosen});print('YOLO TUNING FINISHED',chosen,flush=True)
 dump(out/'locked_settings.json',{'classical':selected['parameters'],'yolo':{'confidence':chosen['confidence'],'nms_iou':chosen['nms_iou'],'imgsz':640},'matching_iou':.5,'selection_split':'valid','test_exposure':'historical test already evaluated in PF3'})
 testpred=predict(model,items['test'],chosen['nms_iou']);dump(out/'yolo_test_predictions.json',testpred)
 cp={a['name']:classical(a,selected['parameters']) for a in items['test']}
 dump(out/'classical_test_predictions.json',cp)
 auditdata=json.loads((out/'audit/audit.json').read_text())
 excluded={x['image_b'] for x in auditdata['cross_split_near_duplicate_candidates'] if x['split_a']=='train' and x['split_b']=='test'}
 reduced=[a for a in items['test'] if a['name'] not in excluded]
 sensitivity=[]
 for name,pr,thr,aware in [('OpenCV localization',cp,0,False),('YOLOv8n localization',testpred,chosen['confidence'],False),('YOLOv8n class aware',testpred,chosen['confidence'],True)]:
  sm,_=score(reduced,pr,aware,threshold=thr);sensitivity.append({'method':name,**sm})
 dump(out/'overlap_excluded_sensitivity.json',{'excluded_images':sorted(excluded),'remaining_images':len(reduced),'interpretation':'Sensitivity analysis after excluding four visually confirmed train/test duplicates. Remaining rack independence is not established; this is not a blind clean test.','results':sensitivity})
 comparison=[]
 for name,pr,thr in [('OpenCV localization',cp,0),('YOLOv8n localization',testpred,chosen['confidence'])]:
  met,rows=score(items['test'],pr,False,threshold=thr);comparison.append({'method':name,**met});table(out/('classical_per_image.csv' if name.startswith('OpenCV') else 'yolo_localization_per_image.csv'),rows)
 table(out/'class_agnostic_test_comparison.csv',comparison)
 met,rows=score(items['test'],testpred,True,threshold=chosen['confidence']);dump(out/'yolo_class_aware_test_metrics.json',met);table(out/'yolo_class_aware_per_image.csv',rows)
 pcs=[]
 for i,n in enumerate(NAMES):
  m,_=score(items['test'],testpred,True,i,chosen['confidence']);pcs.append({'class_id':i,'class':n,**m})
 table(out/'per_class_operating_metrics.csv',pcs);export_inventory(items['test'],testpred,chosen['confidence'],out/'inventory')
 # Export preselected challenge candidates using image evidence only, not prediction errors.
 # These automatic tags are proxies; human confirmation is explicitly required.
 conditions=[]
 for a in items['test']:
  im=cv2.imread(a['file']);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mean=float(gray.mean());density=len(a['gt'])
  conditions.append({'image':a['name'],'mean_gray_0_255':mean,'ground_truth_instances':density,'low_light_proxy':mean<70,'dense_rack_proxy':density>=15,'cable_occlusion_human_tag':'','angled_view_human_tag':'','glare_human_tag':'','human_confirmed':'','notes':''})
 table(out/'condition_review.csv',conditions)
 groups={}
 for name,key in [('low_light_proxy','low_light_proxy'),('dense_rack_proxy','dense_rack_proxy')]:
  names={c['image'] for c in conditions if c[key]};subset=[a for a in items['test'] if a['name'] in names];m,_=score(subset,testpred,True,threshold=chosen['confidence']);groups[name]={'images':len(subset),'status':'automatic exploratory proxy, not a manually validated failure-case set',**m}
 dump(out/'exploratory_condition_metrics.json',groups)
 # Run Ultralytics AP evaluator against a writable dataset copy, avoiding source cache writes.
 copy=out.parent/'evaluation_data';copy.mkdir(exist_ok=True)
 for sp in ['valid','test']:
  if not (copy/sp).exists():shutil.copytree(data/sp,copy/sp)
 cfg={'path':str(copy.resolve()),'train':'valid/images','val':'valid/images','test':'test/images','nc':len(NAMES),'names':NAMES}
 (copy/'data.yaml').write_text(yaml.safe_dump(cfg))
 results=model.val(data=str(copy/'data.yaml'),split='test',imgsz=640,batch=1,device='cpu',workers=0,conf=.001,iou=chosen['nms_iou'],max_det=300,plots=True,save_json=True,project=str(out),name='ultralytics_test',exist_ok=False,verbose=False)
 dump(out/'ultralytics_test_metrics.json',{'aggregate':{k:float(v) for k,v in results.results_dict.items()},'evaluator_settings':{'conf':.001,'nms_iou':chosen['nms_iou'],'max_det':300,'imgsz':640,'device':'cpu','split':'test'},'interpretation':'AP evaluator metrics are separate from custom fixed operating threshold metrics; follow-up test evaluation'})
 for name,col in [('mAP50',results.box.ap50),('mAP50_95',results.box.ap)]:
  for cls,v in zip(results.box.ap_class_index,col):pcs[int(cls)][name]=float(v)
 table(out/'per_class_test_results.csv',pcs)
 cleanlist=copy/'test_overlap_excluded.txt';cleanlist.write_text('\n'.join(str(copy/'test/images'/a['name']) for a in reduced)+'\n')
 cfg['test']=str(cleanlist.resolve());(copy/'data_overlap_excluded.yaml').write_text(yaml.safe_dump(cfg))
 cr=model.val(data=str(copy/'data_overlap_excluded.yaml'),split='test',imgsz=640,batch=1,device='cpu',workers=0,conf=.001,iou=chosen['nms_iou'],max_det=300,plots=True,save_json=False,project=str(out),name='ultralytics_overlap_excluded',exist_ok=False,verbose=False)
 dump(out/'ultralytics_overlap_excluded_metrics.json',{'images':len(reduced),'aggregate':{k:float(v) for k,v in cr.results_dict.items()},'interpretation':'Overlap-excluded exploratory sensitivity analysis; rack independence not established.'})
 # Per-class inventory count error against available annotations, including zero counts.
 countrows=[]
 for i,n in enumerate(NAMES):
  diffs=[]
  for a in items['test']:
   gc=sum(g[0]==i for g in a['gt']);pc=sum(p[0]==i and p[5]>=chosen['confidence'] for p in testpred[a['name']]);diffs.append(abs(gc-pc))
  countrows.append({'class':n,'mean_absolute_count_error_per_image':float(np.mean(diffs)),'images':len(diffs)})
 table(out/'inventory_count_errors.csv',countrows)
 assert all(sha(Path(f))==v for f,v in originals.items()),'SOURCE CHANGED'
 dump(out/'baseline_preservation.json',{'verified_unchanged':True,'sources':originals})
 print('EVALUATION COMPLETE',json.dumps({'comparison':comparison,'yolo_class_aware':met}),flush=True)
if __name__=='__main__':main()
