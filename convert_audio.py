
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

EXT = {".m4a", ".mp3", ".opus", ".ogg", ".flac", ".wav", ".aac", ".wma", ".mp4"}


def convert(src_dir, dst_dir):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in EXT)
    print(f"{len(files)} files found in {src_dir}")
    failed = []
    for i, p in enumerate(files, 1):
        rel = "_".join(p.relative_to(src_dir).with_suffix("").parts)
        out = dst_dir / f"{rel}.wav"
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(p),
                            "-ar", "16000", "-ac", "1", str(out)])
        if r.returncode != 0:
            failed.append(p)
        print(f"[{i}/{len(files)}] {out.name}")
    print(f"\nDone. {len(files) - len(failed)} converted, {len(failed)} failed.")
    for p in failed:
        print("  FAILED:", p)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python convert_audio.py "SRC_FOLDER" "DST_FOLDER"')
    convert(sys.argv[1], sys.argv[2])