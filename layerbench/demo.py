"""Procedural original section snapshots of a filament-road interface coupon."""
from datetime import datetime,timedelta,timezone

import numpy as np

from .frame import Frame,Scene


TRAINING_SOURCE="layerbench-lb5-filament-road-v1"
TRAINING_LABEL="LB-5 · Synthetic layer section and repeat"
WIDTH,HEIGHT=466,288
ANCHORS=((81,22),(140,18),(197,24),(261,20),(321,23),(382,18))


def coupon_image(index):
    y,x=np.indices((HEIGHT,WIDTH))
    image=np.zeros((*y.shape,3),dtype=float)+[47.,54.,63.]
    plate=(x>=26)&(x<=438)&(y>=40)&(y<=249)
    image[plate]=[68.,73.,80.]
    for base in (101,179):
        for k,(center,radius) in enumerate(ANCHORS):
            offset=(k%3)-1
            upper=((x-center)/radius)**2+((y-base)/19)**2<=1
            lower=((x-center-offset*5)/(radius+2))**2+((y-base-27)/18)**2<=1
            image[upper|lower]=[211.-k*2,184.+k,163.+k*2]
            dark=((x-center+2)/6)**2+((y-base-13)/4)**2<=1
            if (index==1 and k==3) or (index==3 and k==1):
                image[dark]=[66.,62.,65.]
            outer=((x-center+radius*.55)/5)**2+((y-base+4)/4)**2<=1
            if k==2 and base==179:
                image[outer]=[79.,72.,72.]
    rail=((y>=229)&(y<=234)&(x>31)&(x<434)) | ((y>=50)&(y<=53)&(x>35)&(x<428))
    image[rail]=[116.,125.,132.]
    noise=np.random.default_rng(991+index).normal(0,1.8,size=y.shape)
    image+=noise[...,None]
    return np.rint(np.clip(image,0,255)).astype(np.uint8)


def survey_frames():
    at=datetime(2026,11,24,10,35,tzinfo=timezone.utc)
    names=["LB-5 · Original layer section","LB-5 · Section repeat","LB-5 · Light reference","LB-5 · Alternate repeat"]
    scenes=[]
    for index,name in enumerate(names):
        native=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,3):
            native[114:122,250:254]=False
        measurement=Scene.read({"name":name,"captured_at":(at+timedelta(minutes=5*index)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"Synthetic optical section bench",
            "specimen_kind":"layer-section" if index==0 else "repeat-section",
            "specimen_part":"whole-specimen","mm_per_pixel":.02,
            "notes":"Procedural optical example, not an actual adhesion test."},synthetic=True)
        scenes.append(Frame(coupon_image(index),native,measurement))
    return scenes
