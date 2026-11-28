"""Small-area original pore and specimen-edge measurements."""
import numpy as np
from scipy.ndimage import binary_erosion,label

from .colour import luminance_from_frame
from .cover import share,summaries
from .repeat import gap_ceiling
from .spatial import read_polygon
from .values import integer,member,rounded,value_range


PORE_ORDERING = ("pore_area", "short_chord")


def _half_down(value):
    """Nearest integer pixel; an exact half-cell centre takes the smaller pixel."""
    return int(np.ceil(float(value) - 0.5))


def _chord(dark, native, light, ceiling, row, column, dr, dc):
    """Walk one direction from the origin over continuous, measured dark pixels."""
    height, width = dark.shape
    span = 0
    r, c = row + dr, column + dc
    while 0 <= r < height and 0 <= c < width and native[r, c] and dark[r, c]:
        span += 1
        r += dr
        c += dc
    if not (0 <= r < height and 0 <= c < width):
        return span, None, False, False
    measured = bool(native[r, c])
    brighter = measured and light[r, c] > ceiling
    return span, [c, r], measured, brighter

def _pore_chords(parts, component, origin, native, light, ceiling):
    """Measure the horizontal and vertical original-pixel chords through a pore origin."""
    row, column = origin
    member_pixels = parts == component
    dark = member_pixels & native & (light <= ceiling)
    left, left_xy, left_measured, left_bright = _chord(dark, native, light, ceiling, row, column, 0, -1)
    right, right_xy, right_measured, right_bright = _chord(dark, native, light, ceiling, row, column, 0, 1)
    up, up_xy, up_measured, up_bright = _chord(dark, native, light, ceiling, row, column, -1, 0)
    down, down_xy, down_measured, down_bright = _chord(dark, native, light, ceiling, row, column, 1, 0)
    horizontal = left + 1 + right
    vertical = up + 1 + down
    horizontal_complete = left_measured and left_bright and right_measured and right_bright
    vertical_complete = up_measured and up_bright and down_measured and down_bright
    return {
        "horizontal_chord_pixels": horizontal,
        "vertical_chord_pixels": vertical,
        "chords_complete": bool(horizontal_complete and vertical_complete),
        "origin_xy": [column, row],
        "horizontal_right_outer_xy": right_xy,
        "horizontal_left_outer_xy": left_xy,
        "vertical_upper_outer_xy": up_xy,
        "vertical_lower_outer_xy": down_xy,
    }


def pore_regions(frame,params):
    outline,selected=read_polygon(params.get("points"),frame.shape)
    rim=integer(params.get("edge_px",2),"Exclude outer sample pixels",1,20)
    minimum=integer(params.get("minimum_pixels",4),"Minimum observed pore size",1,20000)
    chord_floor=integer(params.get("minimum_short_chord_pixels",4),"Minimum shorter chord pixels",1,20000)
    ordering=member(params.get("pore_ordering","pore_area"),PORE_ORDERING,"Pore ordering")
    body=binary_erosion(selected,iterations=rim)
    light,native=luminance_from_frame(frame)
    original=body&native
    pore=original&(light<=gap_ceiling(params))
    parts,count=label(pore)
    rows=summaries(parts,light,frame.metadata.mm_per_pixel,minimum,75)
    adopted=0
    for entry in rows:
        component=entry["patch"]
        origin_x=_half_down(entry["centre"][0])
        origin_y=_half_down(entry["centre"][1])
        inside = bool(native[origin_y, origin_x] and pore[origin_y, origin_x] and parts[origin_y, origin_x] == component)
        chord=_pore_chords(parts,component,(origin_y,origin_x),native,light,gap_ceiling(params)) if inside else {
            "horizontal_chord_pixels":0,"vertical_chord_pixels":0,"chords_complete":False,
            "origin_xy":[origin_x,origin_y],"horizontal_right_outer_xy":None,"horizontal_left_outer_xy":None,
            "vertical_upper_outer_xy":None,"vertical_lower_outer_xy":None,
        }
        short_chord=min(chord["horizontal_chord_pixels"],chord["vertical_chord_pixels"])
        usable=bool(inside and chord["chords_complete"] and short_chord>=chord_floor)
        entry["origin_xy"]=chord["origin_xy"]
        entry["origin_inside_pore"]=inside
        entry["horizontal_chord_pixels"]=chord["horizontal_chord_pixels"]
        entry["vertical_chord_pixels"]=chord["vertical_chord_pixels"]
        entry["short_chord_pixels"]=short_chord
        entry["chords_complete"]=chord["chords_complete"]
        entry["adopted"]=usable
        entry["horizontal_right_outer_xy"]=chord["horizontal_right_outer_xy"]
        entry["horizontal_left_outer_xy"]=chord["horizontal_left_outer_xy"]
        entry["vertical_upper_outer_xy"]=chord["vertical_upper_outer_xy"]
        entry["vertical_lower_outer_xy"]=chord["vertical_lower_outer_xy"]
        if usable:
            adopted+=1
    if ordering=="pore_area":
        rows.sort(key=lambda item:(-item["samples"],item["patch"]))
    else:
        rows.sort(key=lambda item:(-(item["short_chord_pixels"] if item["adopted"] else -1),-item["samples"],item["patch"]))
    components=[item["patch"] for item in rows]
    mask=np.isin(parts,components)
    return {
        "title":"Visible section pores","annotation":outline.tolist(),
        "statistics":{"body_original_pixels":int(original.sum()),"candidate_dark_regions":count,
                      "reported_pores":len(rows),"retained_pore_pixels":int(mask.sum()),
                      "adopted_pores":adopted,"minimum_short_chord_pixels":chord_floor,
                      "pore_ordering":ordering},
        "pores":rows,"legend":"Dark optical profiles are mapped from original detector observations. "
                 "Chords run along the original row and column through each pore's rounded centre origin; "
                 "a pore is adopted only when both chords terminate at measured pixels brighter than the dark-pore threshold "
                 "and the shorter chord reaches the required length.",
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
