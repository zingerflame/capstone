import base64
import json
from pathlib import Path
import threading
from .constants import ENDPOINT, FALLBACK, MATCHES, PROJECT, ROOT, VLMInput, VLMOutput
from .score import checked, transition, call, changed_call, clean_commentary

RECIPE = json.loads(Path(__file__).with_name("request.json").read_text())

def image(data):
    return {"inlineData":{"mimeType":"image/jpeg","data":base64.b64encode(data).decode()}}

class CommentaryGenerator:
    def __init__(self, match):
        self.local = threading.local()
        self.parts = []
        if match:
            self.parts.append({"text":"Match roster: "+" / ".join(MATCHES[match]["players"])})
            manifest = ROOT/"data/court-references.json"
            if manifest.exists():
                for ref in json.loads(manifest.read_text()):
                    if ref["clip"].startswith(f"tenniset_{match}_") and (ROOT/"data"/ref["path"]).is_file():
                        self.parts.extend([{"text":f"Court reference: {ref['full_name']} | {ref['box_id']}"},
                                           image((ROOT/"data"/ref["path"]).read_bytes())])

    def request(self,url,body):
        if not hasattr(self.local,"session"):
            import google.auth
            from google.auth.transport.requests import AuthorizedSession
            creds,_ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"],
                                          quota_project_id=PROJECT)
            self.local.session = AuthorizedSession(creds)
        response = self.local.session.post(url,json=body,timeout=(8,90))
        response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        return VLMOutput.model_validate_json("".join(x.get("text","") for x in parts if not x.get("thought")))

    def generate(self, item: VLMInput):
        parts = [{"text":f"Anchor: {item.event.timestamp:.3f} seconds."},*self.parts]
        if item.context and item.context.timestamp <= item.event.timestamp:
            parts.append({"text":"ESPN through anchor: "+item.context.text})
        for i,f in enumerate(item.event.frames,1):
            boxes = json.dumps([b.model_dump() for b in f.boxes])
            parts.extend([{"text":f"Frame {i} | {f.timestamp:.3f} s | source frame {f.source_frame} | person boxes (normalized xyxy): {boxes}"}, image(f.jpeg)])
        parts.extend([{"text":"Previous commentary (oldest first): "+json.dumps(item.history["lines"])},
                      {"text":"Score history: "+json.dumps(item.history["score"])}])
        body = {"systemInstruction":{"parts":[{"text":RECIPE["PROMPT"]}]},
                "contents":[{"role":"user","parts":parts}],"generationConfig":RECIPE["CONFIG"]}
        try:
            return self.request(f"https://aiplatform.us.rep.googleapis.com/v1/{ENDPOINT}:generateContent",body),ENDPOINT
        except Exception as first:
            url = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/models/{FALLBACK}:generateContent"
            try:
                return self.request(url,body),FALLBACK
            except Exception as second:
                raise RuntimeError(f"Tuned endpoint failed ({type(first).__name__}). Fallback failed: {second}") from second

class History:
    def __init__(self):
        self.lines = []
        self.seen = set()
        self.score = dict(last_reported=None,previous_turn_timestamp_seconds=None,
                          previous_turn_score_changed=None,score_changes=[])

    def snapshot(self):
        return dict(lines=self.lines[-3:],score=self.score.copy())

    def commit(self,t,value):
        raw = value.model_dump()
        old, current = self.score["last_reported"], raw["score"]
        report, changed = "", None
        if current:
            try:
                board = checked(current)
                if old:
                    transition(checked(old),board)
                    changed = checked(old)!=board
                if changed or not old:
                    report = call(current,old)
                    if changed:
                        report = changed_call(report,old,current,raw["event"])
                        change = dict(timestamp_seconds=t,from_score=old,to_score=current)
                        self.score["score_changes"] = (self.score["score_changes"]+[change])[-5:]
                self.score["last_reported"] = current
            except (KeyError,ValueError,TypeError,IndexError):
                report,changed = "",None
        self.score.update(previous_turn_timestamp_seconds=t,previous_turn_score_changed=changed)
        play = clean_commentary(value.play_by_play.strip())
        serve = "serv" in (value.event.action_base or "").lower()
        text = " ".join(filter(None,(report,play) if serve else (play,report)))
        if text and text not in self.seen:
            self.lines.append(text)
            self.seen.add(text)
            return text
        return ""
