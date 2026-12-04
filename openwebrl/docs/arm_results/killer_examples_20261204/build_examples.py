#!/usr/bin/env python3
"""Annotated decision screenshots for the qualitative-example gallery (2026-12-04).

Sources (runtime, not published): live candidates killer-examples-20261203/live-strict.json (matched live episodes at the
identical screen), p16 candidates p16-candidates.json (lookahead-teacher picks over many sampled proposals), and the branch
state actions.jsonl (8 replayed continuations per action). Each image marks ADM's pick (purple) and the majority proposal
(gray) on the screen the selector saw; non-click actions are listed in a caption band. Writes <name>.jpg next to this file.
"""
import base64, glob, json, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
K = Path("/gpfs/projects/krishna/zixianma/killer-examples-20261203")
OUT = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
PURPLE, GRAY = (123, 63, 191), (90, 90, 90)
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
def calls_of(text):
    out = []
    for c in CALL.findall(text or ""):
        try: out.append(json.loads(c))
        except ValueError: pass
    return out
def describe(cs):
    s = []
    for c in cs:
        n, a = c.get("name"), c.get("arguments", {})
        if n == "click": s.append("click")
        elif n == "scroll": s.append(f"scroll {a.get('direction', '')}")
        elif n == "write": s.append(f'type "{a.get("message", "")}"')
        elif n == "press_keys": s.append("press " + "+".join(a.get("keys", [])))
        elif n == "done": s.append('answer "' + str(a.get("response", ""))[:70] + '…"')
        elif n == "go_back": s.append("go back")
        else: s.append(n)
    return ", then ".join(s)
def point(cs):
    for c in cs:
        p = c.get("arguments", {}).get("point_2d")
        if p: return p
    return None
def draw(img, picks, name):
    img = img.convert("RGB"); W, H = img.size
    band = 34 * len(picks) + 12
    canvas = Image.new("RGB", (W, H + band), "white"); canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas); f = ImageFont.truetype(FONT, 22); fs = ImageFont.truetype(FONT, 20)
    for k, (label, cs, color) in enumerate(picks):
        p = point(cs)
        if p:
            x, y = p[0] / 1000 * W, p[1] / 1000 * H
            for r, w in ((26, 6),):
                d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=w)
            tb = d.textbbox((0, 0), label, font=f); tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = min(max(x - tw / 2, 4), W - tw - 12); ty = y + 32 if y + 32 + th + 10 < H else y - 32 - th - 10
            d.rounded_rectangle([tx - 6, ty - 4, tx + tw + 6, ty + th + 8], 6, fill=color)
            d.text((tx, ty), label, fill="white", font=f)
        y0 = H + 8 + 34 * k
        d.rectangle([10, y0 + 4, 30, y0 + 24], fill=color)
        d.text((40, y0), f"{label}: {describe(cs)}", fill=(20, 20, 20), font=fs)
    canvas.save(OUT / f"{name}.jpg", quality=88)
    print("wrote", name, canvas.size)
def live_shot(r):
    att = Path(json.load(open(r["file"]))["artifact"]).parent
    s = json.load(open(sorted(glob.glob(str(att / "samples" / "**" / "*.json"), recursive=True))[0]))
    m = re.search(r"base64,([A-Za-z0-9+/=]+)", str(s["images"][r["turn"]]))
    import io; return Image.open(io.BytesIO(base64.b64decode(m.group(1))))
live = json.load(open(K / "live-strict.json"))
def live_row(task, turn, slug):
    return next(r for r in live if task in str(r["key"]) and r["turn"] == turn and r["slug"] == slug)
LIVE = {"carnival": ("0a0fa834ce41b5297c6474293383759d", 3, "arm5-2ed62dd7c4dc"),
        "recreation": ("c09721cc937d4dcfb391a0bc2c574b28", 1, "head5-8b28e54a228f"),
        "phet": ("1ab384fb3a791edfb410213cc6b82151", 19, "head5-f1defdcdfc85"),
        "gsmarena": ("47bfe8a7e0e4e7efc837287b407fbe90", 7, "arm5-c5ec9b4862f6"),
        "arxiv-econ": ("ArXiv--27", 3, "head5-91e7a5a67417")}
for name, (task, turn, slug) in LIVE.items():
    r = live_row(task, turn, slug)
    mi, ma = calls_of(r["cands"][r["picked"]]), calls_of(r["cands"][r["majority_members"][0]])
    draw(live_shot(r), [("ADM pick (1 of 5)", mi, PURPLE), (f"Majority ({r['majority_size']} of 5)", ma, GRAY)], name)
p16 = {c["state"]: c for c in json.load(open(K / "p16-candidates.json"))}
P16 = {"ingush": "5ffe90a12a83bc81bd3a9d2d78d3a6d5", "bohol": "e3a4ffc1490a9ae255ffc4d459bfc237",
       "bhojpuri": "af3d96575aca84f09b7200411667b62d", "thunderstorm": "82b25763124390177464fc867d370dfb",
       "lecun": "88fd5e2e4083c075edd8a735a7fc7279"}
for name, sid in P16.items():
    c = p16[sid]; a = json.load(open(c["anchor"]))
    img = Image.open(a["before_observation"]["screenshot"]["path"])
    g = [json.loads(x) for x in c["good_calls"]]; b = [json.loads(x) for x in c["bad_calls"]]
    draw(img, [(f"Lookahead pick ({round(100 * c['good_share'])}% of proposals)", g, PURPLE),
               (f"Majority ({round(100 * c['bad_share'])}% of proposals)", b, GRAY)], name)
# Zagreb branch state: done (4 of 5) vs scroll (1 of 5)
z = "/gpfs/scrubbed/zixianma/openwebrl-runtime/arm-turn-bonus-preparation/branch-selector-scaleup-20261008/fast1k-20261012/jobs/jobwg204/seg005/attempts/e097f4192584469295ef8317dd3dff72/events/before-002.png"
draw(Image.open(z), [("ADM pick (1 of 5)", [{"name": "scroll", "arguments": {"direction": "down"}}], PURPLE),
                     ("Majority (4 of 5)", [{"name": "done", "arguments": {"response": "The current mayor of Zagreb is Josko Klosović, SDF"}}], GRAY)], "zagreb")
