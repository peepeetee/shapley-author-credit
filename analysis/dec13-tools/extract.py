import json, sys, hashlib
src, uuid, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
raw = open(src, encoding="utf-8").read()
j = json.loads(raw)
data = j["ccr"]["data"] if "ccr" in j else j["data"]
print("events:", len(data))
hit = None
for e in data:
    u = e.get("user") or {}
    if u.get("uuid") == uuid:
        hit = u
print("found:", hit is not None)
if hit is None:
    for e in data:
        u = e.get("user") or {}
        c = u.get("internal_anthropic_catchall") or {}
        print(u.get("uuid"), sorted(c.keys())[:6])
    sys.exit(1)
txt = hit["internal_anthropic_catchall"]["standing_relay_text"]
open(outdir + "/relay.txt", "w", encoding="utf-8", newline="").write(txt)
lines = txt.split("\n")
fences = [i for i, l in enumerate(lines) if l == "```"]
print("total lines:", len(lines), "fence lines at:", fences)
a, b = fences[-2], fences[-1]
block = "\n".join(lines[a + 1:b])
for name, cand in (("plain", block + "\n"), ("lead", "\n" + block + "\n"), ("nonl", block)):
    by = cand.encode("utf-8")
    print(name, hashlib.md5(by).hexdigest(), "lines", cand.count("\n"), "bytes", len(by))
    open(outdir + "/cand-" + name + ".txt", "wb").write(by)
