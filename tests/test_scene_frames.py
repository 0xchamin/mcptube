"""Tests for scene-change frame extraction via ffmpeg."""

import json
import shutil
import subprocess
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from yt_dlp.utils import DownloadError

from mcptube.ingestion.scene_frames import SceneFrameError, SceneFrameExtractor


@pytest.fixture
def extractor():
    return SceneFrameExtractor(threshold=0.4)


@pytest.fixture
def output_dir(tmp_path):
    d = tmp_path / "frames" / "abc123_scenes"
    d.mkdir(parents=True)
    return d


@pytest.fixture
def cached_frames(output_dir):
    """Create fake cached scene frames with metadata."""
    frames = []
    for i in range(3):
        path = output_dir / f"scene_{i+1:04d}.jpg"
        path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)  # fake JPEG header
        frames.append({
            "filename": path.name,
            "timestamp": float(i * 10),
            "index": i,
        })
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(frames, indent=2))
    return frames


class TestInit:
    def test_default_threshold(self):
        ext = SceneFrameExtractor()
        assert ext._threshold == 0.4

    def test_custom_threshold(self):
        ext = SceneFrameExtractor(threshold=0.6)
        assert ext._threshold == 0.6


class TestParseShowinfoTimestamps:
    def test_parse_single_timestamp(self):
        stderr = "[Parsed_showinfo_2 @ 0x1234] n:   0 pts:  12345 pts_time:1.234 pos:5678\n"
        ts = SceneFrameExtractor._parse_showinfo_timestamps(stderr)
        assert len(ts) == 1
        assert abs(ts[0] - 1.234) < 0.001

    def test_parse_multiple_timestamps(self):
        stderr = (
            "[Parsed_showinfo_2 @ 0x1] n:0 pts:0 pts_time:0.000 pos:0\n"
            "[Parsed_showinfo_2 @ 0x1] n:1 pts:1000 pts_time:10.500 pos:100\n"
            "[Parsed_showinfo_2 @ 0x1] n:2 pts:2000 pts_time:25.750 pos:200\n"
        )
        ts = SceneFrameExtractor._parse_showinfo_timestamps(stderr)
        assert len(ts) == 3
        assert abs(ts[0] - 0.0) < 0.001
        assert abs(ts[1] - 10.5) < 0.001
        assert abs(ts[2] - 25.75) < 0.001

    def test_parse_no_showinfo_lines(self):
        stderr = "frame=100 fps=25 time=00:00:04.00 bitrate=1000kbps\n"
        ts = SceneFrameExtractor._parse_showinfo_timestamps(stderr)
        assert ts == []

    def test_parse_empty_stderr(self):
        ts = SceneFrameExtractor._parse_showinfo_timestamps("")
        assert ts == []

    def test_parse_mixed_output(self):
        stderr = (
            "Input #0, mov,mp4 from 'stream.mp4'\n"
            "[Parsed_showinfo_2 @ 0x1] n:0 pts:0 pts_time:5.000 pos:0\n"
            "frame=50 fps=25\n"
            "[Parsed_showinfo_2 @ 0x1] n:1 pts:1000 pts_time:15.000 pos:100\n"
            "Output #0, image2\n"
        )
        ts = SceneFrameExtractor._parse_showinfo_timestamps(stderr)
        assert len(ts) == 2
        assert abs(ts[0] - 5.0) < 0.001
        assert abs(ts[1] - 15.0) < 0.001


class TestParseDuration:
    def test_parses_hours_minutes_seconds(self):
        stderr = "  Duration: 01:02:03.50, start: 0.000000, bitrate: 142 kb/s\n"
        assert SceneFrameExtractor._parse_duration(stderr) == 3723.5

    def test_unknown_duration(self):
        assert SceneFrameExtractor._parse_duration("  Duration: N/A, start: 0\n") == 0.0


class TestSelectEvenly:
    """Even distribution of the frame budget across the runtime (issue #11)."""

    def test_under_budget_returns_everything(self):
        cands = [1.0, 2.0, 3.0]
        assert SceneFrameExtractor._select_evenly(cands, 50, 100.0) == cands

    def test_never_exceeds_budget(self):
        cands = [float(i) for i in range(500)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 500.0)
        assert len(sel) == 50

    def test_only_returns_real_candidates(self):
        cands = [i * 3.7 for i in range(400)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 1480.0)
        assert set(sel).issubset(set(cands))

    def test_result_is_sorted_and_unique(self):
        cands = [i * 0.5 for i in range(600)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 300.0)
        assert sel == sorted(sel)
        assert len(set(sel)) == len(sel)

    def test_spreads_past_a_front_loaded_cluster(self):
        """The failure in issue #11: an intro that eats the whole budget."""
        # 200 scene changes in the first 20s, then 30 spread over 1000s.
        cands = [i * 0.1 for i in range(200)] + [20.0 + i * 32.0 for i in range(30)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 1000.0)
        # first-N would have stopped at 4.9s; this must reach the end.
        assert sel[-1] > 900.0
        # and must not spend the whole budget on the intro.
        assert sum(1 for t in sel if t < 20.0) < 50

    def test_unknown_duration_falls_back_to_positional_spacing(self):
        cands = [float(i) for i in range(300)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 0.0)
        assert len(sel) == 50
        assert sel == sorted(sel)

    def test_backfills_when_buckets_are_empty(self):
        """All candidates in one bucket still spends the full budget."""
        cands = [i * 0.001 for i in range(500)]
        sel = SceneFrameExtractor._select_evenly(cands, 50, 1000.0)
        assert len(sel) == 50


class TestCaching:
    def test_load_cached_frames(self, extractor, output_dir, cached_frames):
        loaded = extractor._load_cached(output_dir)
        assert loaded is not None
        assert len(loaded) == 3
        assert loaded[0]["timestamp"] == 0.0
        assert loaded[1]["timestamp"] == 10.0
        assert loaded[2]["timestamp"] == 20.0

    def test_load_cached_returns_none_when_no_metadata(self, extractor, output_dir):
        loaded = extractor._load_cached(output_dir)
        assert loaded is None

    def test_load_cached_returns_none_when_files_missing(self, extractor, output_dir):
        meta = [{"filename": "missing.jpg", "timestamp": 0.0, "index": 0}]
        (output_dir / "metadata.json").write_text(json.dumps(meta))
        loaded = extractor._load_cached(output_dir)
        assert loaded is None

    def test_save_metadata(self, extractor, output_dir):
        frames = [
            {"path": output_dir / "scene_0001.jpg", "timestamp": 5.0, "index": 0},
            {"path": output_dir / "scene_0002.jpg", "timestamp": 15.0, "index": 1},
        ]
        extractor._save_metadata(output_dir, frames)
        meta_path = output_dir / "metadata.json"
        assert meta_path.exists()
        data = json.loads(meta_path.read_text())
        assert len(data) == 2
        assert data[0]["filename"] == "scene_0001.jpg"
        assert data[1]["timestamp"] == 15.0


class TestOutputDir:
    @patch("mcptube.ingestion.scene_frames.settings")
    def test_output_dir_path(self, mock_settings, tmp_path):
        mock_settings.frames_dir = tmp_path / "frames"
        path = SceneFrameExtractor._output_dir("abc123")
        assert path == tmp_path / "frames" / "abc123_scenes"


def _mock_ydl(mock_ydl_class, path, side_effect=None, info=None):
    ydl = mock_ydl_class.return_value
    ydl.__enter__.return_value = ydl
    ydl.__exit__.return_value = False
    ydl.extract_info.side_effect = side_effect
    ydl.extract_info.return_value = info
    ydl.prepare_filename.return_value = str(path)
    return ydl


@patch("mcptube.ingestion.scene_frames.yt_dlp.YoutubeDL", new_callable=MagicMock)
class TestDownloadVideo:
    def test_successful_download(self, mock_ydl_class, extractor, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"x")
        ydl = _mock_ydl(mock_ydl_class, video, info={"id": "abc123"})
        assert extractor._download_video("abc123", tmp_path) == video
        assert ydl.extract_info.call_args.kwargs["download"] is True

    def test_no_info(self, mock_ydl_class, extractor, tmp_path):
        _mock_ydl(mock_ydl_class, tmp_path / "video.mp4", info=None)
        with pytest.raises(SceneFrameError, match="no info"):
            extractor._download_video("abc123", tmp_path)

    def test_missing_file(self, mock_ydl_class, extractor, tmp_path):
        _mock_ydl(mock_ydl_class, tmp_path / "video.mp4", info={"id": "abc123"})
        with pytest.raises(SceneFrameError, match="no file"):
            extractor._download_video("abc123", tmp_path)

    def test_retries_on_403(self, mock_ydl_class, extractor, tmp_path):
        video = tmp_path / "video.mp4"
        video.write_bytes(b"x")
        refused = DownloadError("HTTP Error 403: Forbidden")
        ydl = _mock_ydl(mock_ydl_class, video, side_effect=[refused, {"id": "abc123"}])
        assert extractor._download_video("abc123", tmp_path) == video
        assert ydl.extract_info.call_count == 2

    def test_gives_up_after_repeated_403(self, mock_ydl_class, extractor, tmp_path):
        refused = DownloadError("HTTP Error 403: Forbidden")
        ydl = _mock_ydl(mock_ydl_class, tmp_path / "video.mp4", side_effect=refused)
        with pytest.raises(SceneFrameError, match="Failed to download"):
            extractor._download_video("abc123", tmp_path)
        assert ydl.extract_info.call_count == 3

    def test_other_errors_are_not_retried(self, mock_ydl_class, extractor, tmp_path):
        gone = DownloadError("Video unavailable")
        ydl = _mock_ydl(mock_ydl_class, tmp_path / "video.mp4", side_effect=gone)
        with pytest.raises(SceneFrameError, match="unavailable"):
            extractor._download_video("abc123", tmp_path)
        assert ydl.extract_info.call_count == 1

    def test_download_timeout(self, mock_ydl_class, extractor, tmp_path):
        extractor._DOWNLOAD_TIMEOUT = -1

        def extract(url, download):
            mock_ydl_class.call_args.args[0]["progress_hooks"][0]({"status": "downloading"})

        _mock_ydl(mock_ydl_class, tmp_path / "video.mp4", side_effect=extract)
        with pytest.raises(SceneFrameError, match="timed out"):
            extractor._download_video("abc123", tmp_path)


class TestLiveStreams:
    @pytest.mark.parametrize("status", ["is_live", "is_upcoming"])
    def test_rejected_before_download(self, extractor, tmp_path, status):
        """Uses the real yt-dlp filter handling; only the network lookup is faked."""
        info = {
            "id": "abc123", "title": "t", "extractor": "youtube", "extractor_key": "Youtube",
            "live_status": status,
            "formats": [{
                "format_id": "1", "url": "https://stream.example.com/v.mp4", "ext": "mp4",
                "height": 480, "vcodec": "avc1", "acodec": "none", "protocol": "https",
            }],
        }

        def lookup(ydl, url, download):
            return ydl.process_ie_result(info, download=download)

        with (
            patch("mcptube.ingestion.scene_frames.yt_dlp.YoutubeDL.extract_info", lookup),
            patch("mcptube.ingestion.scene_frames.yt_dlp.YoutubeDL.dl") as dl,
            pytest.raises(SceneFrameError, match="Live or upcoming"),
        ):
            extractor._download_video("abc123", tmp_path)
        dl.assert_not_called()


class TestExtractWithFfmpeg:
    @patch("mcptube.ingestion.scene_frames.subprocess.run")
    def test_successful_extraction(self, mock_run, extractor, output_dir):
        # Create fake frame files as if ffmpeg wrote them
        for i in range(2):
            (output_dir / f"scene_{i+1:04d}.jpg").write_bytes(b"\xff\xd8" + b"\x00" * 50)

        mock_run.return_value = MagicMock(
            returncode=0,
            stderr=(
                "[Parsed_showinfo_2 @ 0x1] n:0 pts:0 pts_time:5.000 pos:0\n"
                "[Parsed_showinfo_2 @ 0x1] n:1 pts:1000 pts_time:20.000 pos:100\n"
            ),
        )

        frames = extractor._extract_with_ffmpeg(Path("video.mp4"), output_dir, 50)
        assert len(frames) == 2
        assert frames[0]["timestamp"] == 5.0
        assert frames[1]["timestamp"] == 20.0

    @patch("mcptube.ingestion.scene_frames.subprocess.run")
    def test_ffmpeg_failure_no_frames(self, mock_run, extractor, output_dir):
        mock_run.return_value = MagicMock(returncode=1, stderr="Error: invalid input")
        with pytest.raises(SceneFrameError, match="ffmpeg failed"):
            extractor._extract_with_ffmpeg(Path("video.mp4"), output_dir, 50)

    @patch("mcptube.ingestion.scene_frames.subprocess.run")
    def test_ffmpeg_timeout(self, mock_run, extractor, output_dir):
        import subprocess
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ffmpeg", timeout=120)
        with pytest.raises(SceneFrameError, match="timed out"):
            extractor._extract_with_ffmpeg(Path("video.mp4"), output_dir, 50)

    @patch("mcptube.ingestion.scene_frames.subprocess.run")
    def test_ffmpeg_not_found(self, mock_run, extractor, output_dir):
        mock_run.side_effect = FileNotFoundError()
        with pytest.raises(SceneFrameError, match="ffmpeg not found"):
            extractor._extract_with_ffmpeg(Path("video.mp4"), output_dir, 50)

    @patch("mcptube.ingestion.scene_frames.subprocess.run")
    def test_ffmpeg_nonzero_but_frames_produced(self, mock_run, extractor, output_dir):
        """ffmpeg sometimes returns non-zero but still writes frames."""
        (output_dir / "scene_0001.jpg").write_bytes(b"\xff\xd8" + b"\x00" * 50)
        mock_run.return_value = MagicMock(
            returncode=1,
            stderr="[Parsed_showinfo_2 @ 0x1] n:0 pts:0 pts_time:3.000 pos:0\n",
        )
        frames = extractor._extract_with_ffmpeg(Path("video.mp4"), output_dir, 50)
        assert len(frames) == 1


class TestExtractSceneFrames:
    @patch.object(SceneFrameExtractor, "_output_dir")
    def test_returns_cached(self, mock_dir, extractor, output_dir, cached_frames):
        mock_dir.return_value = output_dir
        frames = extractor.extract_scene_frames("abc123")
        assert len(frames) == 3

    @patch.object(SceneFrameExtractor, "_output_dir")
    def test_max_frames_limits_cached(self, mock_dir, extractor, output_dir, cached_frames):
        mock_dir.return_value = output_dir
        frames = extractor.extract_scene_frames("abc123", max_frames=2)
        assert len(frames) == 2

    @pytest.mark.parametrize("fails", [False, True])
    @patch.object(SceneFrameExtractor, "_output_dir")
    def test_temporary_download_is_deleted(self, mock_dir, extractor, output_dir, fails):
        mock_dir.return_value = output_dir
        seen = []

        def download(video_id, dest_dir):
            path = dest_dir / "video.mp4"
            path.write_bytes(b"x")
            seen.append(path)
            return path

        extract = MagicMock(return_value=[])
        if fails:
            extract.side_effect = SceneFrameError("ffmpeg failed")
        with (
            patch.object(extractor, "_download_video", side_effect=download),
            patch.object(extractor, "_extract_with_ffmpeg", extract),
        ):
            if fails:
                with pytest.raises(SceneFrameError):
                    extractor.extract_scene_frames("abc123")
            else:
                extractor.extract_scene_frames("abc123")
        assert seen and not seen[0].parent.exists()

    @patch.object(SceneFrameExtractor, "_output_dir")
    def test_failure_removes_partial_frames(self, mock_dir, extractor, output_dir):
        mock_dir.return_value = output_dir

        def partial(video_path, out, max_frames):
            (out / "scene_0001.jpg").write_bytes(b"x")
            raise SceneFrameError("ffmpeg timed out")

        with (
            patch.object(extractor, "_download_video"),
            patch.object(extractor, "_extract_with_ffmpeg", side_effect=partial),
            pytest.raises(SceneFrameError, match="timed out"),
        ):
            extractor.extract_scene_frames("abc123")
        assert list(output_dir.iterdir()) == []

    @patch.object(SceneFrameExtractor, "_output_dir")
    def test_disk_error_is_reported(self, mock_dir, extractor, output_dir):
        mock_dir.return_value = output_dir
        with (
            patch.object(extractor, "_download_video", side_effect=OSError("No space left")),
            pytest.raises(SceneFrameError, match="No space left"),
        ):
            extractor.extract_scene_frames("abc123")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
class TestRealFfmpeg:
    """Runs the real ffmpeg command on a generated clip; needs no network."""

    def test_extracts_scene_changes(self, extractor, tmp_path):
        def download(video_id, dest_dir):
            path = dest_dir / "video.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error",
                    "-f", "lavfi", "-i", "color=black:s=320x240:d=1",
                    "-f", "lavfi", "-i", "color=white:s=320x240:d=1",
                    "-filter_complex", "[0][1]concat=n=2",
                    str(path),
                ],
                check=True,
            )
            return path

        out = tmp_path / "abc123_scenes"
        with (
            patch.object(SceneFrameExtractor, "_output_dir", return_value=out),
            patch.object(extractor, "_download_video", side_effect=download),
        ):
            frames = extractor.extract_scene_frames("abc123")
        assert len(frames) == 1
        assert frames[0]["timestamp"] == pytest.approx(1.0, abs=0.1)
        assert frames[0]["path"].read_bytes().startswith(b"\xff\xd8")
        assert not list(out.glob("*.mp4"))

    def test_frames_reach_the_end_when_scenes_exceed_the_cap(self, extractor, tmp_path):
        """Quick cuts early on must not use up the cap and hide the late scenes."""
        video = tmp_path / "video.mp4"
        # Black/white flips every 0.2s for 2s, then every 2s until 10s.
        flips = "if(lt(T,2),mod(floor(T*5+0.01),2),mod(floor(T/2+0.01),2))"
        subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-f", "lavfi", "-i", "color=black:s=64x64:r=10:d=10",
                "-vf", f"geq=lum='255*{flips}':cb=128:cr=128",
                str(video),
            ],
            check=True,
        )
        out = tmp_path / "out"
        out.mkdir()
        frames = extractor._extract_with_ffmpeg(video, out, 5)
        assert len(frames) == 5
        assert frames[-1]["timestamp"] == pytest.approx(8.0, abs=0.2)
        assert [f["path"].name for f in frames] == [f"scene_{n:04d}.jpg" for n in range(1, 6)]
        assert all(f["path"].read_bytes().startswith(b"\xff\xd8") for f in frames)
