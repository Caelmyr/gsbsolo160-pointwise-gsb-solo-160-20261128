"""Reread saved interface geometry and compare original light on an aligned coupon."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .layers import material_light
from .spatial import read_polygon
from .values import InputError,integer,mapping,rounded,sequence,value_range


def saved_pore_evidence(store, raw, frame):
    """Resolve a saved Visible section pores finding into its actually adopted pores."""
    record = mapping(raw, "Saved pore finding")
    result_id = record.get("result")
    if not isinstance(result_id, str):
        raise InputError("Choose a saved pore finding.")
    result = store.find_result(result_id)
    if result.operation != "section-pores":
        raise InputError("Choose a saved Visible section pores finding.")
    handles = store.verify_result_sources(result)
    source = handles[0]
    current = frame.metadata
    if (source.measurement.orientation != current.orientation
            or abs(source.measurement.mm_per_pixel / current.mm_per_pixel - 1) > .005):
        raise InputError("Choose a pore finding from a same-grid repeat with matching pixel spacing and orientation.")
    loaded = store.load_frame(source)
    if loaded.shape != frame.shape:
        raise InputError("Choose a pore finding recorded on this detector grid.")
    pores = [row for row in result.report.get("pores", []) if isinstance(row, dict) and row.get("adopted") is True]
    if not pores:
        raise InputError("The saved pore finding contains no adopted pores.")
    return {"result": result.id, "grid": list(frame.shape), "pores": pores}


def landing_selection(frame,params):
    raw=params.get("landing")
    if raw is None:
        return read_polygon(params.get("points"),frame.shape)
    record=mapping(raw,"Saved original landing")
    if record.get("grid")!=list(frame.shape):
        raise InputError("Choose section photos on the saved landing's detector grid.")
    scale=value_range(record.get("scale_mm"),"Saved pixel spacing",.001,10)
    if abs(scale/frame.metadata.mm_per_pixel-1)>.005:
        raise InputError("Keep the original pixel spacing of the saved landing.")
    rows=[integer(n,"Saved row",0,frame.shape[0]-1) for n in sequence(record.get("rows"),"Saved rows",2,2)]
    columns=[integer(n,"Saved column",0,frame.shape[1]-1)
             for n in sequence(record.get("columns"),"Saved columns",1,frame.shape[1])]
    selection=np.zeros(frame.shape,dtype=bool)
    selection[np.ix_(rows,columns)]=True
    left,right=min(columns),max(columns)
    top,bottom=min(rows),max(rows)
    outline=np.array([[left,top],[right,top],[right,bottom],[left,bottom]],dtype=float)
    return outline,selection


def gap_ceiling(params):
    return value_range(params.get("gap_ceiling",.23),"Maximum light of dark gap",.01,.9)


def landing_repeat(frame,params):
    outline,requested=landing_selection(frame,params)
    light,native=luminance_from_frame(frame)
    observed=requested&native
    gap=observed&(light<=gap_ceiling(params))
    total=int(requested.sum())
    available=int(observed.sum())
    dark=int(gap.sum())
    return {
        "title":"Landing repeat check","annotation":outline.tolist(),
        "statistics":{"expected_original_pixels":total,"observed_original_pixels":available,"dark_gap_pixels":dark,
                      "original_coverage":share(available,total),"gap_fraction":share(dark,available)},
        "legend":"Reads original darker gap cues within the actual saved landing's two native rows.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":gap,"uncertain":requested&~native}


def material_footprint(frame,params):
    outline,marked=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    observed=marked&native
    material=observed&(light>=material_light(params))
    size=frame.metadata.mm_per_pixel
    return {
        "title":"Visible extrusion footprint","annotation":outline.tolist(),
        "statistics":{"original_pixels":int(observed.sum()),"bright_material_pixels":int(material.sum()),
                      "original_bright_area_mm2":rounded(material.sum()*size**2,6),
                      "original_support_fraction":share(observed.sum(),marked.sum())},
        "legend":"Shows native optical sections seen in the marked region.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":material,"uncertain":marked&~native}


def paired_gaps(first,second,params):
    if second.shape!=first.shape or abs(second.metadata.mm_per_pixel/first.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use sections already aligned on the same detector grid.")
    outline,area=read_polygon(params.get("points"),first.shape)
    light_a,valid_a=luminance_from_frame(first)
    light_b,valid_b=luminance_from_frame(second)
    measured=area&valid_a&valid_b
    cutoff=gap_ceiling(params)
    a=measured&(light_a<=cutoff)
    b=measured&(light_b<=cutoff)
    return {
        "title":"Paired section gap visibility","annotation":outline.tolist(),
        "statistics":{"paired_original_pixels":int(measured.sum()),"dark_both":int((a&b).sum()),
                      "dark_first_only":int((a&~b).sum()),"dark_repeat_only":int((b&~a).sum())},
        "legend":"Only jointly measured same-grid source positions are compared.",
    },{"main":np.where(measured,light_b-light_a,np.nan),"support":measured,"selection":a^b,"uncertain":area&~measured}


def cold_sections(frame,params):
    polygon,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    measured=area&native
    shadow=measured&(light<=gap_ceiling(params))
    signals=light[shadow]
    return {
        "title":"Dark optical reference stock","annotation":polygon.tolist(),
        "statistics":{"original_pixels":int(measured.sum()),"dark_reference_pixels":len(signals),
                      "median_dark":rounded(np.median(signals),6) if len(signals) else None,
                      "p90_dark":rounded(np.quantile(signals,.9),6) if len(signals) else None},
        "legend":"Measurements describe available optical dark reference pixels.",
    },{"main":np.where(measured,light,np.nan),"support":measured,"selection":shadow}
