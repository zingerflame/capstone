"""Regenerate the scored direct Vertex splits from reviewed anchor-frame labels."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT / "evaluation"))
from score_history import PROMPT, ScoreHistory


def build():
    folder=ROOT/"score-aware"
    labels=json.loads((folder/"reviewed.json").read_text())
    index=json.loads((ROOT/"index.json").read_text())
    for split in ("train","validation","test"):
        source=(ROOT/"train_of_thought"/(split+".jsonl")).read_text(encoding="utf-8").splitlines()
        entries=sorted((r for r in index if r["split"]==split),key=lambda r:r["line"])
        assert len(entries)==len(source)
        histories={}
        timestamps={}
        answers=[]
        for n,(entry,raw) in enumerate(zip(entries,source),1):
            row=json.loads(raw)
            video=entry["label"].split("_")[0]
            label=labels[entry["label"]]
            assert n==entry["line"] and label["frame"]==entry["frames"][1]
            assert label["frame"]>timestamps.get(video,-1)
            timestamps[video]=label["frame"]
            state=histories.setdefault(video,ScoreHistory())
            user,model=row["contents"]
            assert user["parts"][-1]["text"].startswith("Previous commentary")
            user["parts"][-1:]=state.parts()
            old=json.loads(model["parts"][0]["text"])
            old["event"].update(label.get("event_override", {}))
            anchor=float(user["parts"][0]["text"].split()[1])
            result=state.apply(dict(event=old["event"],score=label["score"],play_by_play=label["play_by_play"]),anchor)
            assert result["score_check"]["status"]!="rejected",entry["label"]
            assert result["play_by_play"]==label["play_by_play"]
            target={key:result[key] for key in ("event","previous_score","score","score_changes","play_by_play","score_report")}
            model["parts"]=[{"text":json.dumps(target,ensure_ascii=False)}]
            row["systemInstruction"]["parts"]=[{"text":PROMPT}]
            answers.append(json.dumps(row,ensure_ascii=False))
        (folder/(split+".jsonl")).write_text("\n".join(answers)+"\n",encoding="utf-8")


if __name__=="__main__":
    build()
