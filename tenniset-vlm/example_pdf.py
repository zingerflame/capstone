"""Render both variants of one actual held-out input, including every image."""
from pathlib import Path
import json
import textwrap
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent
def record(task, n):
    return json.loads((ROOT/task/"test.jsonl").read_text(encoding="utf8").splitlines()[n-1])

def render(n=14):
    event, line = record("events", n), record("commentary", n)
    parts = event["contents"][0]["parts"]
    images = [ROOT/("assets/"+p["fileData"]["fileUri"].split("/assets/")[1]) for p in parts if "fileData" in p]
    captions = [p["text"] for p in parts if "text" in p]
    assert len(images)==5
    c=canvas.Canvas(str(ROOT/"Tenniset-VLM-input-example.pdf"),pagesize=(720,810))
    c.setTitle("Tenniset | Inside one VLM example")
    def txt(x,y,value,size=12,bold=False,color="#17343B"):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        c.drawString(x,y,value)
    def paragraph(x,y,value,width=90,size=12):
        for l in textwrap.wrap(value,width):
            txt(x,y,l,size)
            y-=size+5
        return y-8
    def page(heading, num):
        txt(36,768,"TENNISET   /   SPORTS COMMENTARY",11,True,"#087D71")
        txt(36,718,heading,29,True)
        c.setStrokeColor(HexColor("#B6CACA"))
        c.line(36,692,684,692)
        txt(36,24,f"V010   /   test row {n}                                              Tenniset VLM inputs                                      {num} / 4",10)
    def img(path,x,y,w,h):
        im=ImageReader(str(path))
        iw,ih=im.getSize()
        scale=min(w/iw,h/ih)
        c.drawImage(im,x+(w-iw*scale)/2,y+(h-ih*scale)/2,iw*scale,ih*scale)
    page("What the model receives",1)
    y=658
    for label in captions[:3]:
        y=paragraph(36,y,label)
    txt(36,531,"Full-court player references",18,True)
    for i in range(2):
        img(images[i],36+i*330,269,308,229)
        txt(36+i*330,247,captions[3+i],10,True)
    txt(36,192,"Additional input for direct commentary",17,True)
    history=line["contents"][0]["parts"][-1]["text"]
    y=170
    for sentence in json.loads(history.split(": ",1)[1]):
        y=paragraph(36,y,sentence)
    c.showPage()
    page("The three selected frames",2)
    for i,img_path in enumerate(images[2:]):
        y=475-i*206
        img(img_path,112,y,496,195)
        txt(36,y+86,f"0{i+1}",17,True,"#087D71")
        txt(112,y-12,captions[5+i].split(" | person boxes")[0],10)
    c.showPage()
    page("Retrieved person boxes",3)
    paragraph(36,656,"Each column corresponds to one event frame. Coordinates are normalized to the image width and height and are ordered x1, y1, x2, y2.")
    for i,cap in enumerate(captions[5:]):
        x=36+218*i
        txt(x,581,f"Frame {i+1}",16,True)
        boxes=json.loads(cap.split("xyxy): ")[1])
        y=548
        for obj in boxes:
            txt(x,y,obj["box_id"],11,True,"#087D71")
            txt(x,y-16,"  ".join(f"{v:.5f}" for v in obj["xyxy"]),9)
            y-=48
    c.showPage()
    page("Instructions and training targets",4)
    y=654
    for title,r in [("Event generation",event),("Direct commentary",line)]:
        txt(36,y,title,18,True)
        y=paragraph(36,y-27,r["systemInstruction"]["parts"][0]["text"],88)
        txt(36,y-4,"Supervised answer",11,True,"#087D71")
        y=paragraph(36,y-24,r["contents"][1]["parts"][0]["text"],84)-28
    c.showPage()
    c.save()
if __name__=="__main__":
    render()
