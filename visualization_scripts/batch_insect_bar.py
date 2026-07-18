import subprocess
import os
import sys
import time

# insect_bar.py lives in the same folder as this batch script
script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "insect_bar.py")

# ── Folders to process ────────────────────────────────────────────────────────
# Each entry is the path to a folder of rembg-processed insect images.
input_paths = [
    r"/Users/automeris/Desktop/MPViz/13",
    r"/Users/automeris/Desktop/MPViz/14",
    r"/Users/automeris/Desktop/MPViz/15"
]

# ── Shared insect_bar.py settings (passed as CLI args) ────────────────────────
# Remove or comment out any you want to leave at their defaults.
BAR_ARGS = [
    "--width",   "2000",
    "--scale",   "0.2",
    "--padding", "2",
    # "--background", "255,255,255",   # uncomment for white background
    # "--outline",                      # uncomment to draw coloured outlines
    # "--no-sort-by-size",              # uncomment to disable size sorting
    # "--no-sort-large-bottom",         # uncomment to put smallest at bottom
    # "--cluster",                      # uncomment to enable perceptual clustering
    # "--limit", "500",                 # uncomment to cap images per folder
]

# ─────────────────────────────────────────────────────────────────────────────

start_time_overall = time.time()
succeeded = []
failed    = []

for i, input_path in enumerate(input_paths, start=1):
    folder_name = os.path.basename(os.path.normpath(input_path))
    print(f"\n{'='*60}")
    print(f"[{i}/{len(input_paths)}] Processing: {folder_name}")
    print(f"  Path: {input_path}")

    if not os.path.isdir(input_path):
        print(f"  ⚠  Folder not found — skipping.")
        failed.append(input_path)
        continue

    t0 = time.time()
    try:
        subprocess.run(
            [sys.executable, script_path, "--input", input_path] + BAR_ARGS,
            check=True
        )
        elapsed = time.time() - t0
        print(f"  ✓ Done in {elapsed:.1f}s")
        succeeded.append(input_path)
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"  ✗ FAILED after {elapsed:.1f}s (exit code {e.returncode})")
        failed.append(input_path)

# ── Summary ───────────────────────────────────────────────────────────────────
total = time.time() - start_time_overall
hours   = int(total // 3600)
minutes = int((total % 3600) // 60)
seconds = total % 60

print(f"\n{'='*60}")
print(f"Batch complete: {len(succeeded)} succeeded, {len(failed)} failed")
print(f"Total time: {hours:02d}:{minutes:02d}:{seconds:.1f}s")

if failed:
    print("\nFailed folders:")
    for p in failed:
        print(f"  ✗ {p}")
