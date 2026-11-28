"""Inspect original neighboring rows of a filament extrusion section."""
from itertools import product

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError,integer,member,rounded,value_range


def material_light(params):
    return value_range(params.get("polymer_minimum",.36),"Minimum observed polymer light",.02,.96)


def landing_choice(params):
    return member(params.get("landing_choice","most_columns"),("most_columns","highest_ratio"),
                  "Landing selection")


def landing_ratio_floor(params):
    return value_range(params.get("minimum_landing_ratio",.9),"Required upper landing ratio",.01,1)


def landing_targets(selected, shape, scale):
    shared=sorted(set(selected["upper_original_columns"])&set(selected["lower_original_columns"]))
    return {"rows":[selected["upper_row"],selected["lower_row"]],
            "columns":shared,"witness_xy":list(selected["witness_xy"]),
            "grid":list(shape),"scale_mm":scale}


def layer_window(frame,params):
    outline,area=read_polygon(params.get("points"),frame.shape)
    original=np.flatnonzero(area.any(axis=1))
    if len(original)<2:
        raise InputError("Choose a region with two adjacent original rows.")
    top=integer(params.get("interface_upper_row",int(original[len(original)//2-1])),"Upper original row",0,frame.shape[0]-2)
    bottom=top+1
    if not (area[top].any() and area[bottom].any()):
        raise InputError("Both original rows must be inside the marked interface region.")
    light,native=luminance_from_frame(frame)
    recorded=area&native
    polymer=recorded&(light>=material_light(params))
    marks,_=label(polymer)
    size=integer(params.get("minimum_landing_pixels",6),"Minimum measured cross-section size",2,30000)
    floor=landing_ratio_floor(params)
    candidates=[]
    for number in np.intersect1d(marks[top],marks[bottom]):
        if not number:
            continue
        upper=np.flatnonzero(marks[top]==number)
        lower=np.flatnonzero(marks[bottom]==number)
        shared=np.intersect1d(upper,lower)
        if not len(shared):
            continue
        if len(upper)+len(lower)<size:
            continue
        ratio=len(shared)/len(upper)
        anchor=int(shared[np.argmin(abs(shared-np.median(shared)))])
        candidates.append({"landing":int(number),"upper_row":top,"lower_row":bottom,
                          "upper_original_columns":upper.tolist(),"lower_original_columns":lower.tolist(),
                          "upper_width_px":int(len(upper)),"lower_width_px":int(len(lower)),
                          "landing_columns":int(len(shared)),"upper_landing_ratio":rounded(ratio,5),
                          "meets_ratio":bool(ratio>=floor),"adopted":False,"witness_xy":[anchor,bottom]})
    candidates.sort(key=lambda item:item["upper_original_columns"][0])
    return outline,light,recorded,marks,candidates


def choose_landing(candidates, params):
    """Pick the saved landing by column count or by share of the upper columns."""
    choice=landing_choice(params)
    eligible=[item for item in candidates if item["meets_ratio"]]
    if not eligible:
        return None
    if choice=="highest_ratio":
        return min(eligible,key=lambda item:(-item["upper_landing_ratio"],
                                             -item["landing_columns"],
                                             item["upper_original_columns"][0]))
    return min(eligible,key=lambda item:(-item["landing_columns"],
                                         -item["upper_landing_ratio"],
                                         item["upper_original_columns"][0]))


def landing_ledger(frame,params):
    outline,light,original,labels,candidates=layer_window(frame,params)
    choice=choose_landing(candidates,params)
    for item in candidates:
        item["adopted"]=bool(choice is not None and item["landing"]==choice["landing"])
    guidance=landing_targets(choice,frame.shape,frame.metadata.mm_per_pixel) if choice else None
    selected=labels==choice["landing"] if choice else np.zeros(frame.shape,dtype=bool)
    note=("No listed landing reaches the required upper landing ratio."
          if choice is None else
          "Adopted landing kept with its own two adjacent original rows and shared material columns.")
    return {
        "title":"Layer landing ledger","annotation":outline.tolist(),
        "statistics":{"native_pixels":int(original.sum()),"listed_landings":len(candidates),
                      "adoptable_landings":sum(item["meets_ratio"] for item in candidates),
                      "adopted_landing_columns":choice["landing_columns"] if choice else None,
                      "adopted_upper_columns":choice["upper_width_px"] if choice else None,
                      "adopted_upper_ratio":choice["upper_landing_ratio"] if choice else None},
        "decision":{"usable":choice is not None,"reason":note},
        "landings":candidates,"guidance":guidance,
        "legend":"A landing column has measured material on both adjacent original rows of the same column;"
                 " a landing is adopted only when its landing columns reach the required share of its upper material columns.",
    },{"main":np.where(original,light,np.nan),"support":original,"selection":selected,"landing_labels":labels}


def layer_line(frame,params):
    h,w=frame.shape
    points=image_points(params.get("points") or [[0,h//2],[w-1,h//2]],frame.shape,"Original polymer profile",2,2)
    xy=np.clip(np.rint(points).astype(int),[0,0],[w-1,h-1])
    columns=sorted(xy[:,0].tolist())
    y=int(xy[0,1])
    if y!=xy[1,1]:
        raise InputError("Choose a horizontal original detector row.")
    luminance,native=luminance_from_frame(frame)
    region=np.zeros(frame.shape,dtype=bool)
    region[y,columns[0]:columns[1]+1]=True
    known=region&native
    red=known&(luminance>=material_light(params))
    keys=list(range(columns[0],columns[1]+1))
    return {
        "title":"Original layer light profile","annotation":[[columns[0],y],[columns[1],y]],
        "statistics":{"observed_pixels":int(known.sum()),"bright_material_pixels":int(red.sum())},
        "profile":{"original_column":keys,"luminance":[rounded(luminance[y,x],6) if known[y,x] else None for x in keys]},
        "legend":"Measures native light and the original clear polymer threshold along one row."
    },{"main":np.where(known,luminance,np.nan),"support":known,"selection":red,"path":known}


def material_pieces(frame,params):
    outline,area=read_polygon(params.get("points"),frame.shape)
    luminance,native=luminance_from_frame(frame)
    original=area&native
    pixels=original&(luminance>=material_light(params))
    ids,count=label(pixels)
    minimum=integer(params.get("minimum_pixels",8),"Minimum observed polymer feature",1,20000)
    rows=summaries(ids,luminance,frame.metadata.mm_per_pixel,minimum,70)
    kept=np.isin(ids,[m["patch"] for m in rows])
    return {
        "title":"Observed bead regions","annotation":outline.tolist(),
        "statistics":{"observed_pixels":int(original.sum()),"material_components":count,
                      "reported_components":len(rows),"bright_area_mm2":rounded(kept.sum()*frame.metadata.mm_per_pixel**2,6)},
        "beads":rows,"legend":"Reports optical section area on the detector plane rather than a bond-strength claim.",
    },{"main":np.where(original,luminance,np.nan),"support":original,"selection":kept,"uncertain":area&~native}


def surface_cells(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    luminance,native=luminance_from_frame(frame)
    observed=area&native
    warm=observed&(luminance>=material_light(params))
    step=integer(params.get("cell_px",12),"Original section cell size",3,80)
    rows=[]
    for y,x in product(range(0,frame.shape[0],step),range(0,frame.shape[1],step)):
        block=np.s_[y:y+step,x:x+step]
        n=int(observed[block].sum())
        if n:
            count=int(warm[block].sum())
            rows.append({"original_top":y,"original_left":x,"measured_pixels":n,
                         "material_pixels":count,"material_fraction":share(count,n)})
    return {
        "title":"Section material cells","annotation":vertices.tolist(),
        "statistics":{"measured_cells":len(rows),"original_pixels":int(observed.sum()),"polymer_pixels":int(warm.sum())},
        "cells":rows,"legend":"Original optical material fraction in fixed detector cells.",
    },{"main":np.where(observed,luminance,np.nan),"support":observed,"selection":warm}
