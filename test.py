import zipfile, os, cv2, numpy as np, pickle

zip_path = 'travel_2026_complete_directors_cut.zip'
with zipfile.ZipFile(zip_path, 'r') as zf:
    bad = zf.testzip()
    infos = [(i.filename, i.file_size, i.compress_size) for i in zf.infolist()]
    os.makedirs('/tmp/verify_v9', exist_ok=True)
    zf.extractall('/tmp/verify_v9')

print("ZIP testzip bad file:", bad)
print("ZIP entries:", infos)

mp4_path = '/tmp/verify_v9/travel_2026_complete_42s.mp4'
cap = cv2.VideoCapture(mp4_path)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fc_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

cnt = 0
targets = {0, 22, 148, 308, 636, 826, 955, 1007}
stats = {}
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if cnt in targets:
        bd = int(((fr[310:1550, :, 0] > 235) & (fr[310:1550, :, 1] > 235) & (fr[310:1550, :, 2] > 235)).sum())
        stats[cnt] = (float(fr.mean()), bd)
        if cnt in (22, 148, 308, 826, 1007):
            cv2.imwrite(f'verify_v9_f{cnt}.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cnt += 1
cap.release()

print(f"Video: {w}x{h} | {fps:.2f} fps | meta_fc={fc_meta} | seq_read={cnt} | duration={cnt/fps:.2f}s")
for k in sorted(stats):
    m, bd = stats[k]
    print(f"  f={k:4d} ({k/fps:5.2f}s): mean_luma={m:.1f} | white_core_px={bd}")

with open('/tmp/track_v9.pkl', 'rb') as f:
    pkg = pickle.load(f)
meta = pkg['meta']
print("\nVerified meta:")
print(f"  total_km={meta['total_km']:.2f}, trips={meta['n_trips']}, active_days={meta['active_days']}, unique_places={meta['unique_places']}")
print(f"  date_range={meta['date_start']}..{meta['date_end']}, privacy_clusters={meta['privacy_clusters']}")
for m, km in sorted(meta['mode_km'].items(), key=lambda x: -x[1]):
    print(f"  {m:22s}: {km:8.2f} km ({meta['mode_cnt'][m]:3d} trips)")
print("Monthly km:", [(m, round(meta['monthly_km'].get(m, 0), 2)) for m in range(1, 13)])