import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODES = {
    "Compare all three": ("compare-three", "*/three-way/*/results.json", "three-way.mp4"),
    "Event VLM + commentary LLM": ("full", "*/results.json", "vlm-plus-llm.mp4"),
    "Direct VLM": ("direct-only", "*/direct/*/results.json", "direct-vlm.mp4"),
}
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def jsonlines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

class Frontend:
    def __init__(self, window):
        self.window = window
        window.title("Sports commentary | Tenniset VLM")
        window.geometry("1120x820")
        frame = ttk.Frame(window, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Tenniset commentary", font=("Segoe UI", 21)).pack(anchor="w")
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=6)
        self.mode = ttk.Combobox(bar, values=list(MODES), state="readonly", width=30)
        self.mode.current(0)
        self.mode.pack(side="left")
        self.mode.bind("<<ComboboxSelected>>", lambda _: self.load_results())
        self.run = ttk.Button(bar, text="Run notebook pipeline", command=self.start)
        self.run.pack(side="left", padx=8)
        self.play = ttk.Button(bar, text="Play output video", command=lambda: os.startfile(self.video))
        self.play.pack(side="left")
        self.status = tk.StringVar()
        ttk.Label(frame, textvariable=self.status).pack(anchor="w")
        self.event = ttk.Combobox(frame, state="readonly", width=38)
        self.event.pack(anchor="w", pady=5)
        self.event.bind("<<ComboboxSelected>>", lambda _: self.render())
        self.images = ttk.Frame(frame)
        self.images.pack(anchor="w")
        self.details = ScrolledText(frame, height=15, wrap="word", font=("Segoe UI", 11))
        self.details.pack(fill="both", expand=True, pady=6)
        self.log = ScrolledText(frame, height=5, wrap="word", state="disabled")
        self.log.pack(fill="x")
        index = [x for x in read(ROOT/"index.json") if x["split"] == "test"]
        self.parts = {i["label"]: e["contents"][0]["parts"] for i,e in zip(index,jsonlines(ROOT/"events/test.jsonl"),strict=True)}
        self.messages = queue.Queue()
        self.load_results()

    def load_results(self):
        _, pattern, video = MODES[self.mode.get()]
        result = max((HERE/"runs").glob(pattern), key=lambda p:p.stat().st_mtime, default=None)
        data = read(result) if result else []
        self.rows = data["results"] if isinstance(data,dict) else data
        self.video = result.parent/video if result else None
        self.play.configure(state="normal" if self.video and self.video.exists() else "disabled")
        self.status.set(f"{len(self.rows)} saved events  |  Notebook test reel")
        self.event.set("")
        self.event.configure(values=[r["id"] for r in self.rows])
        if self.rows:
            self.event.current(0)
        self.render()

    def render(self):
        for widget in self.images.winfo_children():
            widget.destroy()
        self.photos = []
        self.details.configure(state="normal")
        self.details.delete("1.0","end")
        if self.rows:
            row = self.rows[self.event.current()]
            for part in self.parts[row["id"]]:
                if "fileData" not in part:
                    continue
                path = ROOT/"assets"/part["fileData"]["fileUri"].split("/assets/",1)[1]
                with Image.open(path) as im:
                    im.thumbnail((204,135))
                    photo = ImageTk.PhotoImage(im)
                self.photos.append(photo)
                caption = path.stem if "court-refs" in path.parts else "Frame " + path.stem.lstrip("0")
                ttk.Label(self.images,image=photo,text=caption,compound="top").pack(side="left",padx=2)
            fields = [("two_stage_commentary","Event VLM + LLM"),("direct_commentary","Direct VLM"),("event_first_commentary","Event-first VLM"),("generated_commentary","Generated commentary"),("reference_commentary","Ground truth"),("predicted_event","Predicted event"),("two_stage_event","Two-stage event"),("event_first_event","Event-first prediction"),("event","Event")]
            for key,title in fields:
                if row.get(key):
                    value = row[key]
                    self.details.insert("end",title+"\n"+(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False))+"\n\n")
        self.details.configure(state="disabled")

    def start(self):
        mode = MODES[self.mode.get()][0]
        self.run.configure(state="disabled")
        self.mode.configure(state="disabled")
        self.status.set("Running notebook pipeline…")
        def worker():
            env = os.environ.copy()
            env["PYTHON"] = str(Path(sys.executable).with_name("python.exe"))
            deps = Path.home()/"Documents/Codex/2026-10-24/i-w/work/deps"
            if deps.is_dir():
                env["PYTHONPATH"] = os.pathsep.join(filter(None,[env.get("PYTHONPATH"),str(deps)]))
            try:
                with subprocess.Popen(["powershell.exe","-NoProfile","-File",str(HERE/"run-tenniset.ps1"),mode], cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,text=True,errors="replace",creationflags=subprocess.CREATE_NO_WINDOW) as proc:
                    for line in proc.stdout:
                        self.messages.put(line)
                    self.messages.put(proc.wait())
            except OSError as exc:
                self.messages.put(str(exc)+"\n")
                self.messages.put(1)
        threading.Thread(target=worker,daemon=True).start()
        self.poll()

    def poll(self):
        while not self.messages.empty():
            item = self.messages.get()
            if isinstance(item,int):
                self.mode.configure(state="readonly")
                self.run.configure(state="normal")
                self.load_results()
                self.status.set("Pipeline finished" if item == 0 else "Pipeline failed. See the run log below.")
                return
            self.log.configure(state="normal")
            self.log.insert("end",item)
            self.log.see("end")
            self.log.configure(state="disabled")
        self.window.after(200,self.poll)

if __name__ == "__main__":
    window = tk.Tk()
    Frontend(window)
    window.mainloop()
