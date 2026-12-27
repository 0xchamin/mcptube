"""Frame extraction from YouTube videos via yt-dlp + ffmpeg."""

import logging
import re
import subprocess
from pathlib import Path

import yt_dlp

from mcptube.config import settings

logger = logging.getLogger(__name__)


class FrameExtractionError(Exception):
    """Raised when frame extraction fails."""


class _StreamRefusedError(FrameExtractionError):
    """Raised when YouTube rejects a stream URL with HTTP 403."""


class FrameExtractor:
    """Extracts individual frames from YouTube videos.

    Uses yt-dlp to resolve direct stream URLs (ffmpeg cannot read
    YouTube page URLs directly), then ffmpeg to seek and extract
    a single frame. Frames are cached on disk to avoid re-extraction.
    """

    _ATTEMPTS = 3

    def extract_frame(self, video_id: str, timestamp: float) -> Path:
        """Extract a single frame at the given timestamp.

        Args:
            video_id: YouTube video ID.
            timestamp: Time in seconds to extract frame at.

        Returns:
            Path to the extracted JPEG frame.

        Raises:
            FrameExtractionError: If extraction fails.
        """
        # Check cache first
        cache_path = self._cache_path(video_id, timestamp)
        if cache_path.exists():
            logger.info("Frame cache hit: %s", cache_path)
            return cache_path

        # YouTube intermittently rejects a stream URL; a fresh one usually works.
        for attempt in range(1, self._ATTEMPTS + 1):
            stream_url = self._resolve_stream_url(video_id)
            try:
                self._extract_with_ffmpeg(stream_url, timestamp, cache_path)
                break
            except _StreamRefusedError as e:
                if attempt == self._ATTEMPTS:
                    raise FrameExtractionError(
                        f"YouTube refused the video stream {attempt} times: {e}"
                    ) from e
                logger.info("Stream refused (403), retrying: %s", video_id)

        return cache_path

    def _resolve_stream_url(self, video_id: str) -> str:
        """Resolve a direct stream URL from a YouTube video ID."""
        url = f"https://www.youtube.com/watch?v={video_id}"
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            # Frames need no audio, and YouTube often has no combined stream.
            "format": "bestvideo[ext=mp4]/best[ext=mp4]/bestvideo/best",
            "skip_download": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info is None:
                    raise FrameExtractionError(f"yt-dlp returned no info for: {video_id}")
                stream_url = info.get("url")
                if not stream_url:
                    raise FrameExtractionError(f"No stream URL resolved for: {video_id}")
                return stream_url
        except yt_dlp.utils.DownloadError as e:
            raise FrameExtractionError(f"Failed to resolve stream URL: {e}") from e

    def _extract_with_ffmpeg(self, stream_url: str, timestamp: float, output: Path) -> None:
        """Use ffmpeg to seek and extract a single JPEG frame."""
        output.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-ss", str(timestamp),
            "-i", stream_url,
            # Some ffmpeg builds refuse to write limited-range YUV as JPEG.
            "-vf", "format=yuvj420p",
            "-frames:v", "1",
            "-q:v", "2",
            "-y",
            str(output),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0 or not output.exists():
                output.unlink(missing_ok=True)  # never cache a broken frame
                # The cause is at the end; drop the long signed stream URLs.
                stderr = re.sub(r"https?://\S+", "<stream url>", result.stderr).strip()
                refused = re.search(r"HTTP error 403|403 Forbidden", stderr)
                error = _StreamRefusedError if refused else FrameExtractionError
                raise error(f"ffmpeg failed (code {result.returncode}): {stderr[-300:]}")
            logger.info("Frame extracted: %s", output)
        except subprocess.TimeoutExpired:
            raise FrameExtractionError(f"ffmpeg timed out extracting frame at {timestamp}s")
        except FileNotFoundError:
            raise FrameExtractionError(
                "ffmpeg not found. Install it: https://ffmpeg.org/download.html"
            )

    @staticmethod
    def _cache_path(video_id: str, timestamp: float) -> Path:
        """Generate a deterministic cache path for a frame."""
        settings.frames_dir.mkdir(parents=True, exist_ok=True)
        return settings.frames_dir / f"{video_id}_{timestamp:.2f}.jpg"
