import csv, statistics
from collections import defaultdict

rows = []
with open("latency_log.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append(row)

def col(name):
    return [float(r[name]) for r in rows]

def percentile(data, p):
    data = sorted(data)
    k = (len(data) - 1) * (p / 100)
    lo = int(k); c = k - lo
    return data[lo] + c * (data[lo+1] - data[lo]) if lo + 1 < len(data) else data[lo]

total, pre, inf, post = col("total_ms"), col("preprocessing_ms"), col("inferensi_ms"), col("postprocessing_ms")
tts = [t - a - b - c for t, a, b, c in zip(total, pre, inf, post)]
target = 500
n = len(total)
mean = statistics.mean(total)
sd = statistics.stdev(total) if n > 1 else 0
pct_under = sum(1 for x in total if x < target) / n * 100

print("=== Tabel 4.4: Latensi End-to-End ===")
print(f"n               = {n}")
print(f"Rata-rata       = {mean:.1f} ms")
print(f"Simpangan baku  = {sd:.1f} ms")
print(f"Median          = {statistics.median(total):.1f} ms")
print(f"P95             = {percentile(total, 95):.1f} ms")
print(f"Min / Maks      = {min(total):.1f} / {max(total):.1f} ms")
print(f"% < {target} ms     = {pct_under:.1f}%")
print(f"Kriteria        = {'TERPENUHI' if mean < target else 'BELUM TERPENUHI'}")

print("\n=== Tabel 4.5: Rincian per Tahap ===")
for label, data in [("Preprocessing", pre), ("Inferensi", inf), ("Postprocessing", post), ("TTS", tts), ("Total", total)]:
    avg = sum(data) / len(data)
    print(f"{label:15s} {avg:7.1f} ms  ({avg/mean*100:5.1f}%)")

print("\n=== Rata-rata per Kelas Uang ===")
by_class = defaultdict(list)
for r in rows:
    by_class[r["kelas"]].append(float(r["total_ms"]))
for k, v in by_class.items():
    print(f"{k:20s} n={len(v):3d}  rata-rata={sum(v)/len(v):7.1f} ms")
