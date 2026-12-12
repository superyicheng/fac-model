#!/usr/bin/env python3
"""
render_all.py — drive Blender over the Objaverse manifest → multi-view renders.

  python3 render_all.py --nviews 12 --res 128
Reads /workspace/modelb/data/objaverse_manifest.json, renders each GLB, writes
/workspace/modelb/data/render_index.json : [{concept, wenyan, uid, render_dir, nviews}]
"""
import argparse, json, os, subprocess

BLENDER = "/workspace/blender/blender"
SCRIPT = "/workspace/modelb/render/render_multiview.py"
DATA = "/workspace/modelb/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nviews", type=int, default=12)
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()

    man = json.load(open(os.path.join(DATA, "objaverse_manifest.json"), encoding="utf-8"))
    index = []
    for i, item in enumerate(man):
        outdir = os.path.join(DATA, "renders", f"{item['concept']}_{item['uid'][:8]}")
        try:
            r = subprocess.run(
                [BLENDER, "--background", "--python", SCRIPT, "--",
                 item["glb"], outdir, str(args.nviews), str(args.res)],
                capture_output=True, text=True, timeout=360)
            ok = "RENDER_OK" in r.stdout
        except subprocess.TimeoutExpired:
            ok, r = False, None
        n_png = len([f for f in os.listdir(outdir)]) if os.path.isdir(outdir) else 0
        print(f"[{i+1}/{len(man)}] {item['concept']}({item['wenyan']}) {item['uid'][:8]} "
              f"-> {'OK' if ok else 'FAIL'} ({n_png} files)", flush=True)
        if not ok and r is not None:
            print("   ", (r.stdout or "")[-200:].replace("\n", " "), (r.stderr or "")[-200:].replace("\n", " "))
        if ok:
            index.append({**item, "render_dir": outdir, "nviews": args.nviews, "res": args.res})
    json.dump(index, open(os.path.join(DATA, "render_index.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[done] rendered {len(index)}/{len(man)} objects -> render_index.json", flush=True)


if __name__ == "__main__":
    main()
