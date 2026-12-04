#!/usr/bin/env python3
"""Decision + next three screens for both sides of each qualitative example (2026-12-04).

Row 1 follows one real episode after ADM's pick (a successful one), row 2 one after the majority action (a failed one).
Live examples use matched live episodes at the identical screen; branch/p16 examples use the replayed continuations of the
fixed SFT actor. Column 1 is the decision screen; columns 2-4 are the screens after each subsequent action, captioned with that
action. The episode's final answer and verdict close each row. Writes <name>-path.jpg next to this file.
"""
import ast, base64, glob, io, json, re, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
K = Path("/gpfs/projects/krishna/zixianma/killer-examples-20261203")
OUT = Path(__file__).resolve().parent
B, R = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
PURPLE, GRAY = (123, 63, 191), (90, 90, 90)
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TW, PAD = 470, 14
def img64(x):
    m = re.search(r"base64,([A-Za-z0-9+/=]+)", str(x))
    return Image.open(io.BytesIO(base64.b64decode(m.group(1)))).convert("RGB") if m else None
def calls(text):
    out = []
    for c in CALL.findall(text or ""):
        try: out.append(json.loads(c))
        except ValueError: pass
    return out
def describe(cs):
    s = []
    for c in cs:
        n, a = c.get("name"), c.get("arguments", {})
        s.append({"click": "click", "go_back": "go back", "done": "answer"}.get(n) or
                 (f"scroll {a.get('direction', '')}" if n == "scroll" else f'type "{str(a.get("message", ""))[:24]}"' if n == "write"
                  else "press " + "+".join(a.get("keys", [])) if n == "press_keys" else f"go to {str(a.get('url', ''))[:30]}" if n == "goto_url" else n))
    return ", ".join(s) or "(no action)"
def answer(cs):
    for c in cs:
        if c.get("name") == "done": return str(c.get("arguments", {}).get("response", ""))
    return None
def mark(img, cs, color):
    img = img.copy(); d = ImageDraw.Draw(img); W, H = img.size
    for c in cs:
        p = c.get("arguments", {}).get("point_2d")
        if p:
            x, y = p[0] / 1000 * W, p[1] / 1000 * H; d.ellipse([x - 30, y - 30, x + 30, y + 30], outline=color, width=9); break
    return img
def row(shots, caps, color, label, final):
    """shots: decision + up to 3 next screens; caps: caption per shot."""
    th = [s.resize((TW, int(s.size[1] * TW / s.size[0]))) for s in shots]
    h = max(t.size[1] for t in th); fb = ImageFont.truetype(B, 17); fr = ImageFont.truetype(R, 16)
    cap_h = 52; fin = textwrap.wrap(final, 150)[:2]
    W = PAD + 4 * (TW + PAD); H = 34 + h + cap_h + 22 * len(fin) + 14
    c = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(c)
    d.rectangle([0, 0, W, 28], fill=color); d.text((PAD, 4), label, fill="white", font=ImageFont.truetype(B, 19))
    for i, (t, cap) in enumerate(zip(th, caps)):
        x = PAD + i * (TW + PAD); c.paste(t, (x, 34))
        d.rectangle([x, 34, x + TW - 1, 34 + t.size[1] - 1], outline=color if i == 0 else (200, 200, 200), width=3 if i == 0 else 1)
        for k, ln in enumerate(textwrap.wrap(cap, 48)[:2]): d.text((x, 34 + h + 4 + 20 * k), ln, fill=(20, 20, 20), font=fb if i == 0 else fr)
    for k, ln in enumerate(fin): d.text((PAD, 34 + h + cap_h + 22 * k), ln, fill=(20, 20, 20), font=fr)
    return c
def stack(rows, name):
    W = max(r.size[0] for r in rows); H = sum(r.size[1] for r in rows) + 10
    c = Image.new("RGB", (W, H), "white"); y = 0
    for r in rows: c.paste(r, (0, y)); y += r.size[1] + 10
    c.save(OUT / f"{name}-path.jpg", quality=85); print("wrote", name, c.size)
# ---------------- live ----------------
live = json.load(open(K / "live-strict.json"))
def episode(f, turn):
    x = json.load(open(f)); att = Path(x["artifact"]).parent
    s = json.load(open(sorted(glob.glob(str(att / "samples" / "**" / "*.json"), recursive=True))[0]))
    tf = [t["path"] for t in x.get("trace_files") or [] if t["path"].endswith(".jsonl")]
    steps = {y["turn"]: y for y in map(json.loads, open(tf[0]))}
    acts = {t: calls(steps[t]["candidates"][steps[t]["selected_index"]]["action"]) for t in steps if steps[t].get("selected_index") is not None}
    return x, s["images"], acts
def live_side(f, turn, color, label):
    x, imgs, acts = episode(f, turn)
    shots = [mark(img64(imgs[turn]), acts.get(turn, []), color)]; caps = [f"Decision: {describe(acts.get(turn, []))}"]
    for k in range(1, 4):
        t = turn + k
        if t < len(imgs) and img64(imgs[t]) is not None: shots.append(img64(imgs[t])); caps.append(f"Next action: {describe(acts.get(t, []))}" if t in acts else "End")
    last = max(acts) if acts else turn; fin = answer(acts.get(last, [])) or f"(no answer; ended: {x.get('terminate_reason')})"
    verdict = "judged SUCCESS" if x.get("reward") == 1 else "judged FAILURE"
    return row(shots, caps, color, label, f"Final answer ({verdict}, {len(acts) - turn} more steps): {fin}")
LIVE = {"carnival": ("0a0fa834ce41b5297c6474293383759d", 3, "arm5-2ed62dd7c4dc"), "recreation": ("c09721cc937d4dcfb391a0bc2c574b28", 1, "head5-8b28e54a228f"),
        "phet": ("1ab384fb3a791edfb410213cc6b82151", 19, "head5-f1defdcdfc85"), "gsmarena": ("47bfe8a7e0e4e7efc837287b407fbe90", 7, "arm5-c5ec9b4862f6"),
        "arxiv-econ": ("ArXiv--27", 3, "head5-91e7a5a67417")}
for name, (task, turn, slug) in LIVE.items():
    r = next(x for x in live if task in str(x["key"]) and x["turn"] == turn and x["slug"] == slug)
    ok = lambda f: json.load(open(f)).get("reward") == 1
    g = next((f for f in r["minority"]["files"] if ok(f)), r["minority"]["files"][0])
    b = next((f for f in r["majority"]["files"] if not ok(f)), r["majority"]["files"][0])
    stack([live_side(g, turn, PURPLE, f"ADM pick (1 of 5 proposals) — one real episode"),
           live_side(b, turn, GRAY, f"Majority ({r['majority_size']} of 5 proposals) — one real episode")], name)
# ---------------- replayed continuations (branch: Zagreb; p16) ----------------
def cont_side(rec, depth, decision_img, color, label, judged):
    arr = json.load(open(rec["file"])).get("images") or []
    tr = rec.get("trail") or []
    def parse(t):
        out = []
        for c in t["calls"]:
            n, _, rest = c.partition("{")
            try: out.append({"name": n, "arguments": ast.literal_eval("{" + rest) if rest else {}})
            except (ValueError, SyntaxError): out.append({"name": n, "arguments": {}})
        return out
    a0 = parse(tr[0]) if tr else []
    shots = [mark(decision_img, a0, color)]; caps = [f"Decision: {describe(a0)}"]
    for k in range(1, 4):
        if depth + k < len(arr) and k < len(tr) + 1:
            im = img64(arr[depth + k])
            if im is None: break
            shots.append(im); caps.append(f"Next action: {describe(parse(tr[k]))}" if k < len(tr) else "End")
    fa = None
    for t in reversed(tr):
        fa = answer(parse(t))
        if fa: break
    v = ("judged SUCCESS" if rec.get("reward") == 1 else "judged FAILURE") if judged else "not judged"
    return row(shots, caps, color, label, f"Final answer ({v}, {rec.get('steps_after')} steps): {fa or '(none within the continuation)'}")
s2 = [json.loads(l) for l in open(K / "stage2.jsonl")]
zs = "f57b9c8bf03abf28d75a171c42a0a110"
zg = next(x for x in s2 if x["state"] == zs and x["action"] == 1 and x.get("reward") == 1)
zb = next(x for x in s2 if x["state"] == zs and x["action"] == 0)
zimg = Image.open("/gpfs/scrubbed/zixianma/openwebrl-runtime/arm-turn-bonus-preparation/branch-selector-scaleup-20261008/fast1k-20261012/jobs/jobwg204/seg005/attempts/e097f4192584469295ef8317dd3dff72/events/before-002.png").convert("RGB")
stack([cont_side(zg, 2, zimg, PURPLE, "ADM-favoured action (1 of 5 proposals) — one replayed draw", True),
       cont_side(zb, 2, zimg, GRAY, "Majority (4 of 5 proposals) — one replayed draw", True)], "zagreb")
p16 = {c["state"]: c for c in json.load(open(K / "p16-candidates.json"))}
for name, sid in {"ingush": "5ffe90a12a83bc81bd3a9d2d78d3a6d5", "bohol": "e3a4ffc1490a9ae255ffc4d459bfc237", "bhojpuri": "af3d96575aca84f09b7200411667b62d",
                  "thunderstorm": "82b25763124390177464fc867d370dfb", "lecun": "88fd5e2e4083c075edd8a735a7fc7279"}.items():
    c = p16[sid]; a = json.load(open(c["anchor"])); im = Image.open(a["before_observation"]["screenshot"]["path"]).convert("RGB")
    stack([cont_side(c["continuations"]["good"][0], c["depth"], im, PURPLE, f"Lookahead pick ({round(100 * c['good_share'])}% of proposals) — its one continuation", False),
           cont_side(c["continuations"]["bad"][0], c["depth"], im, GRAY, f"Majority ({round(100 * c['bad_share'])}% of proposals) — its one continuation", False)], name)
