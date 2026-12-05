import cv2
from common import nms


def classical(a,params):
 im=cv2.imread(a['file']);h,w=im.shape[:2];scale=640/max(h,w);im=cv2.resize(im,(round(w*scale),round(h*scale)))
 g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);g=cv2.GaussianBlur(g,(params['blur'],)*2,0)
 edge=cv2.Canny(g,params['low'],params['high'])
 cnts,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);res=[];ih,iw=edge.shape
 for c in cnts:
  x,y,bw,bh=cv2.boundingRect(c);area=bw*bh;ar=bw/max(1,bh)
  if not params['min_area']<=area/(ih*iw)<=.7 or not .8<=ar<=18 or bw/iw<.08:continue
  # Geometric score only, no equipment-class prediction.
  score=float(cv2.arcLength(c,True)/max(1,2*(bw+bh)))
  res.append([-1,x/scale,y/scale,(x+bw)/scale,(y+bh)/scale,min(1,score)])
 return nms(res,.5)[:300]
