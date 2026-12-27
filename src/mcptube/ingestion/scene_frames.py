"""Scene-change frame extraction from YouTube videos via ffmpeg."""

import logging
import subprocess
import tempfile
import time
from pathlib import Path

import yt_dlp

from mcptube.config import settings

logger = logging.getLogger(__name__)


class SceneFrameError(Exception):
    """Raised when scene-change frame extraction fails."""


class SceneFrameExtractor:
    """Extracts key frames from YouTube videos using ffmpeg scene-change detection.

    Uses ffmpeg's scene filter to detect visual transitions and extract
    only frames where significant visual change occurs. This is ideal
    for lectures, slides, demos, and presentations where the screen
    content changes at meaningful moments.

    The scene threshold (0.0–1.0) controls sensitivity:
    - Lower = more frames (catches subtle changes)
    - Higher = fewer frames (only major transitions)
    - Default 0.4 is a good balance for most content
    """

    _DEFAULT_THRESHOLD = 0.4
    _MAX_FRAMES = 50  # safety cap
    _MAX_WIDTH = 1280
    _FFMPEG_TIMEOUT = 300  # seconds
    _DOWNLOAD_TIMEOUT = 600  # seconds, across all attempts
    _DOWNLOAD_ATTEMPTS = 3
    _MAX_DOWNLOAD_BYTES = 1024**3  # about 16 hours of 480p
    # Frames need no audio, and YouTube often has no combined stream.
    # 480p keeps the temporary download small; H.264 is the fastest to decode.
    _FORMAT = (
        "bestvideo[height<=480][vcodec^=avc1][protocol=https]"
        "/bestvideo[ext=mp4][height<=480]/bestvideo[height<=480]/best[height<=480]"
    )

    def __init__(self, threshold: float | None = None) -> None:
        """Initialize scene frame extractor.

        Args:
            threshold: Scene-change sensitivity (0.0–1.0). Default 0.4.
        """
        self._threshold = threshold or self._DEFAULT_THRESHOLD

    def extract_scene_frames(
        self,
        video_id: str,
        max_frames: int | None = None,
    ) -> list[dict]:
        """Extract key frames at scene-change points from a YouTube video.

        Args:
            video_id: YouTube video ID.
            max_frames: Maximum frames to extract. Defaults to _MAX_FRAMES.

        Returns:
            List of dicts with keys: "path" (Path), "timestamp" (float), "index" (int)

        Raises:
            SceneFrameError: If extraction fails.
        """
        max_frames = max_frames or self._MAX_FRAMES

        # Ensure output directory exists
        output_dir = self._output_dir(video_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Check cache — if frames already extracted, return them
        cached = self._load_cached(output_dir)
        if cached:
            logger.info("Scene frames cache hit: %d frames for %s", len(cached), video_id)
            return cached[:max_frames]

        # Scene detection reads the whole video, and YouTube throttles direct
        # streaming to about real time, so work from a temporary local copy.
        # The copy is deleted when the block exits, including on errors.
        self._clear_frames(output_dir)  # leftovers from an interrupted run
        try:
            with tempfile.TemporaryDirectory(prefix="mcptube_") as tmp:
                video_path = self._download_video(video_id, Path(tmp))
                frames = self._extract_with_ffmpeg(video_path, output_dir, max_frames)
        except BaseException as e:
            self._clear_frames(output_dir)
            if isinstance(e, OSError):  # e.g. disk full
                raise SceneFrameError(f"Scene extraction failed: {e}") from e
            raise

        logger.info("Extracted %d scene-change frames for %s", len(frames), video_id)
        return frames

    def _download_video(self, video_id: str, dest_dir: Path) -> Path:
        """Download a low-resolution, video-only copy into dest_dir."""
        url = f"https://www.youtube.com/watch?v={video_id}"
        deadline = time.monotonic() + self._DOWNLOAD_TIMEOUT

        def check_deadline(_progress: dict) -> None:
            if time.monotonic() > deadline:
                raise SceneFrameError(
                    f"Video download timed out after {self._DOWNLOAD_TIMEOUT}s: {video_id}"
                )

        def reject_live(info: dict, *, incomplete: bool = False) -> None:
            # A live stream has no end, so it would download until the deadline or beyond.
            if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
                raise SceneFrameError(f"Live or upcoming streams are not supported: {video_id}")

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "format": self._FORMAT,
            "outtmpl": str(dest_dir / "video.%(ext)s"),
            "socket_timeout": 30,
            "progress_hooks": [check_deadline],
            "match_filter": reject_live,
            "max_filesize": self._MAX_DOWNLOAD_BYTES,
            "logger": logger,
        }
        for attempt in range(1, self._DOWNLOAD_ATTEMPTS + 1):
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    if info is None:
                        raise SceneFrameError(f"yt-dlp returned no info for: {video_id}")
                    path = Path(ydl.prepare_filename(info))
                break
            except yt_dlp.utils.DownloadError as e:
                # YouTube intermittently rejects a stream URL; a fresh one usually works.
                if "403" in str(e) and attempt < self._DOWNLOAD_ATTEMPTS:
                    logger.info("Download refused (403), retrying: %s", video_id)
                    continue
                raise SceneFrameError(f"Failed to download video: {e}") from e

        if not path.exists():
            raise SceneFrameError(f"Download produced no file (it may exceed the size limit): {video_id}")
        return path

    def _extract_with_ffmpeg(
        self, video_path: Path, output_dir: Path, max_frames: int
    ) -> list[dict]:
        """Use ffmpeg scene filter to extract key frames."""
        output_pattern = str(output_dir / "scene_%04d.jpg")

        # ffmpeg command:
        # -vf "select='gt(scene,T)',scale='min(W,iw)':-1" — detect scene changes, scale down
        # -fps_mode vfr — variable frame rate (only output selected frames)
        # -frame_pts 1 — write PTS as frame number (for timestamp recovery)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-i", str(video_path),
            "-vf",
            f"select='gt(scene,{self._threshold})',"
            f"scale='min({self._MAX_WIDTH},iw)':-1,showinfo",
            "-fps_mode", "vfr",
            "-frames:v", str(max_frames),
            "-q:v", "2",
            "-y",
            output_pattern,
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._FFMPEG_TIMEOUT,
            )

            if result.returncode != 0:
                # ffmpeg may return non-zero but still produce frames
                if not any(output_dir.glob("scene_*.jpg")):
                    raise SceneFrameError(
                        f"ffmpeg failed (code {result.returncode}): {result.stderr[-300:]}"
                    )

        except subprocess.TimeoutExpired:
            raise SceneFrameError("ffmpeg timed out during scene detection")
        except FileNotFoundError:
            raise SceneFrameError(
                "ffmpeg not found. Install it: https://ffmpeg.org/download.html"
            )

        # Parse timestamps from ffmpeg showinfo output
        timestamps = self._parse_showinfo_timestamps(result.stderr)

        # Build frame list
        frames = []
        for i, path in enumerate(sorted(output_dir.glob("scene_*.jpg"))):
            timestamp = timestamps[i] if i < len(timestamps) else 0.0
            frames.append({
                "path": path,
                "timestamp": timestamp,
                "index": i,
            })

        # Save timestamp metadata for cache
        self._save_metadata(output_dir, frames)

        return frames

    @staticmethod
    def _parse_showinfo_timestamps(stderr: str) -> list[float]:
        """Parse frame timestamps from ffmpeg showinfo filter output.

        showinfo outputs lines like:
            [Parsed_showinfo_2 ...] n: 0 pts: 12345 pts_time:1.234 ...
        """
        import re

        timestamps = []
        pattern = re.compile(r"pts_time:\s*([\d.]+)")
        for line in stderr.split("\n"):
            if "showinfo" in line:
                match = pattern.search(line)
                if match:
                    timestamps.append(float(match.group(1)))
        return timestamps

    def _load_cached(self, output_dir: Path) -> list[dict] | None:
        """Load cached frames if metadata file exists."""
        import json

        meta_path = output_dir / "metadata.json"
        if not meta_path.exists():
            return None

        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            frames = []
            for entry in data:
                path = output_dir / entry["filename"]
                if path.exists():
                    frames.append({
                        "path": path,
                        "timestamp": entry["timestamp"],
                        "index": entry["index"],
                    })
            return frames if frames else None
        except Exception:
            return None

    @staticmethod
    def _save_metadata(output_dir: Path, frames: list[dict]) -> None:
        """Save frame metadata for caching."""
        import json

        meta = [
            {
                "filename": f["path"].name,
                "timestamp": f["timestamp"],
                "index": f["index"],
            }
            for f in frames
        ]
        meta_path = output_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @staticmethod
    def _clear_frames(output_dir: Path) -> None:
        """Remove incomplete scene frames so they can't mix with a later run."""
        for path in output_dir.glob("scene_*.jpg"):
            path.unlink(missing_ok=True)

    @staticmethod
    def _output_dir(video_id: str) -> Path:
        """Get the output directory for scene frames."""
        return settings.frames_dir / f"{video_id}_scenes"
