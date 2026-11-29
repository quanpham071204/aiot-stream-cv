"""MAE of both foam methods vs Claude's visual estimates (not labels) at 6 times per clip."""
import csv, sys
O = sys.argv[1]
T = [0.5, 2.5, 4.5, 6.5, 8.5, 9.9]
EYE = {1: [0, 1, 13, 24, 31, 33], 2: [1, 1, 1, 1, 1, 1], 3: [22, 24, 25, 26, 27, 28],
       4: [20, 28, 45, 65, 78, 80], 5: [0, 1, 15, 35, 43, 45], 6: [12, 25, 35, 42, 45, 47]}
for c, eye in EYE.items():
    rows = list(csv.DictReader(open(f"{O}/ket_qua_clip{c}.csv")))
    out = []
    for k in ("foam_reference", "foam_colour"):
        v = [float(min(rows, key=lambda r: abs(float(r["t"]) - t))[k] or 0) for t in T]
        out.append((k[5:], sum(abs(a - b) for a, b in zip(v, eye)) / len(T), [round(x) for x in v]))
    print(f"clip{c} eye={eye}  " + "  ".join(f"{k}: MAE {m:.1f} {v}" for k, m, v in out))
