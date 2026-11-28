"""Small-area original pore and specimen-edge measurements."""
import numpy as np
from scipy.ndimage import binary_erosion,label

from .colour import luminance_from_frame
from .cover import share,summaries
from .repeat import gap_ceiling
from .spatial import read_polygon
from .values import integer,rounded,value_range


def pore_regions(frame,params):
    outline,selected=read_polygon(params.get("points"),frame.shape)
    rim=integer(params.get("edge_px",2),"Exclude outer sample pixels",1,20)
    minimum=integer(params.get("minimum_pixels",4),"Minimum observed pore size",1,20000)
    body=binary_erosion(selected,iterations=rim)
    light,native=luminance_from_frame(frame)
    original=body&native
    pore=original&(light<=gap_ceiling(params))
    parts,count=label(pore)
    rows=summaries(parts,light,frame.metadata.mm_per_pixel,minimum,75)
    mask=np.isin(parts,[row["patch"] for row in rows])
    return {
        "title":"Visible section pores","annotation":outline.tolist(),
        "statistics":{"body_original_pixels":int(original.sum()),"candidate_dark_regions":count,
                      "reported_pores":len(rows),"retained_pore_pixels":int(mask.sum())},
        "pores":rows,"legend":"Dark optical profiles are mapped from original detector observations.",
    },{"main":np.where(original,light,np.nan),"support":original,"selection":mask,"uncertain":body&~native}


def edge_gaps(frame,params):
    outline,area=read_polygon(params.get("points"),frame.shape)
    width=integer(params.get("rim_px",2),"Original outer strip size",1,20)
    strip=area&~binary_erosion(area,iterations=width)
    light,native=luminance_from_frame(frame)
    known=strip&native
    dark=known&(light<=gap_ceiling(params))
    rows=[]
    for y in np.flatnonzero(strip.any(axis=1)):
        flagged=int(dark[y].sum())
        measured=int(known[y].sum())
        rows.append({"original_row":int(y),"requested_pixels":int(strip[y].sum()),"measured_pixels":measured,
                     "dark_gap_pixels":flagged,"measured_dark_share":share(flagged,measured)})
    return {
        "title":"Outer bead edge gaps","annotation":outline.tolist(),
        "statistics":{"edge_observed_pixels":int(known.sum()),"edge_dark_pixels":int(dark.sum()),
                      "edge_expected_pixels":int(strip.sum())},
        "rows":rows,"legend":"Separates visible dark material-edge cues from missing detector support.",
    },{"main":np.where(known,light,np.nan),"support":known,"selection":dark,"uncertain":strip&~native}


def lead_illumination(frame,params):
    outline,area=read_polygon(params.get("points"),frame.shape)
    width=integer(params.get("rim_px",2),"Reference strip width",1,20)
    cutoff=value_range(params.get("minimum_light",.32),"Minimum observed reference light",.01,.96)
    side=area&~binary_erosion(area,iterations=width)
    light,native=luminance_from_frame(frame)
    measured=side&native
    lit=measured&(light>=cutoff)
    rest=(area&native)&~side
    stock=light[rest]
    return {
        "title":"Section reference illumination","annotation":outline.tolist(),
        "statistics":{"measured_outer_pixels":int(measured.sum()),"lit_outer_pixels":int(lit.sum()),
                      "lit_share":share(lit.sum(),measured.sum()),
                      "median_interior_light":rounded(np.median(stock),6) if len(stock) else None},
        "legend":"Checks apparent illumination of a specimen reference border.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":lit,"uncertain":side&~native}
