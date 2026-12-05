"""Known-answer checks for matching and YOLO-label input handling."""
import tempfile
from pathlib import Path
from complete_project import score,load_labels,iou

def test_duplicate_predictions():
 items=[{'name':'a','gt':[[0,0,0,10,10]]}]
 pred={'a':[[0,0,0,10,10,.9],[0,0,0,10,10,.8]]}
 m,_=score(items,pred,True)
 assert (m['tp'],m['fp'],m['fn'])==(1,1,0)
def test_class_aware_and_agnostic():
 items=[{'name':'a','gt':[[0,0,0,10,10]]}];pred={'a':[[1,0,0,10,10,.9]]}
 a,_=score(items,pred,True);b,_=score(items,pred,False)
 assert (a['tp'],a['fp'],a['fn'])==(0,1,1) and b['tp']==1
 m,_=score(items,pred,False,threshold=.95)
 assert m['precision'] is None and m['recall']==0
 assert iou([0,0,10,10],[5,0,15,10])==1/3

def test_label_roundoff_and_duplicates():
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'label.txt';p.write_text('5 0.4935266821 0.0169895833 0.5631786543 0.0339791667\n0 0.5 0.5 0.5 0.5\n0 0.5 0.5 0.5 0.5\n99 0.5 0.5 0.1 0.1\n')
  b,e=load_labels(p,100,100)
  assert len(b)==2 and len(e)==2 and e[0]['kind']=='duplicate_annotation_removed'
if __name__=='__main__':
 test_duplicate_predictions();test_class_aware_and_agnostic();test_label_roundoff_and_duplicates();print('PASS: duplicate matching, class-aware versus agnostic matching, thresholds, IoU, annotation rounding and duplicate labels.')
