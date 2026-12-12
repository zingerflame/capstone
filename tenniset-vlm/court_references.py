"""Render full-court identity references from reviewed, clip-local person tracks."""
import json
from pathlib import Path

import cv2

# A visually reviewed wide court view for each competitor in each source match.
WINDOWS = (
    "tenniset_V006_001_004", "tenniset_V006_002_000",
    "tenniset_V007_005_001", "tenniset_V007_012_003",
    "tenniset_V008_015_000", "tenniset_V008_019_002",
    "tenniset_V009_010_000", "tenniset_V009_010_001",
    "tenniset_V010_005_002", "tenniset_V010_005_000",
)


def render_references(data, tracking, out, reviews, specs, selected):
    references = {}
    for window in WINDOWS:
        review = reviews[window]
        clip = window.rsplit("_", 1)[0]
        video = clip.split("_")[1]
        name = review["name"]
        full_name, = [n for n in specs[video]["players"] if n.casefold().endswith(name.casefold())]
        directory = data/"tenniset_delta/clips"/clip
        retained = {r["source_frame"]:r for r in json.loads((directory/"clip.json").read_text())["frames"]}
        records = [json.loads(line) for line in (tracking/clip/"frames.jsonl").read_text().splitlines()]
        candidates = []
        for f in records:
            n = f["source_frame"]
            if n not in retained or (video,n) in selected:
                continue
            distance = min(abs(n-i) for i in review["frames"])
            if distance > 12:
                continue
            for obj in f["objects"]:
                if obj.get("track_id") == review["box_id"] and obj["kind"] == "person":
                    candidates.append((distance,n,f,obj))
        distance,n,f,obj = min(candidates,key=lambda c:(c[0],c[1]))
        assert f["frame_id"] == f"{review['source_sha256']}:{n:010d}"
        assert any(r["segment_id"]==f["segment_id"] and r["source_frame"] in review["frames"]
                   and any(o.get("track_id")==review["box_id"] for o in r["objects"]) for r in records)
        image = cv2.imread(str(directory/retained[n]["image"]))
        h,w = image.shape[:2]
        assert (w,h)==(f["width"],f["height"])
        x1,y1,x2,y2 = obj["bbox"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        # Remove scoreboard information from the identity reference only.
        cv2.rectangle(image,(0,0),(w-1,round(.15*h)),(23,32,34),-1)
        color=(66,244,255)
        cv2.rectangle(image,(x1,y1),(x2,y2),(18,28,30),9)
        cv2.rectangle(image,(x1,y1),(x2,y2),color,5)
        title = full_name+"  |  "+review["box_id"]
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw,th),baseline = cv2.getTextSize(title,font,.87,2)
        left=min(x1,w-tw-20)
        top=max(0,y1-th-baseline-16)
        cv2.rectangle(image,(left,top),(left+tw+20,y1),(18,28,30),-1)
        cv2.putText(image,title,(left+10,top+th+5),font,.87,color,2,cv2.LINE_AA)
        path = f"assets/court-refs/{video}/{name.lower().replace(' ','-')}.jpg"
        dest=out/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(dest),image,[cv2.IMWRITE_JPEG_QUALITY,95]):
            raise IOError(dest)
        references[video,name] = dict(name=name,full_name=full_name,path=path,clip=clip,
            frame=n,box_id=review["box_id"],xyxy=obj["bbox"],review=window,source_sha256=review["source_sha256"])
    (out/"court-references.json").write_text(json.dumps(list(references.values()),indent=2),encoding="utf8")
    return references
