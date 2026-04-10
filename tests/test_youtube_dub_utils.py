import json
from pathlib import Path
import unittest

from omnivoice.pipeline.youtube_dub import YouTubeDubConfig, YouTubeDubber, merge_short_segments
from omnivoice.utils.moonshot import extract_json_payload
from omnivoice.utils.subtitles import (
    SubtitleSegment,
    format_srt_timestamp,
    has_blocking_warnings,
    load_segments_json,
    refresh_segments_analysis,
    warning_summary,
    write_segments_json,
)


class YouTubeDubUtilsTest(unittest.TestCase):
    def test_format_srt_timestamp(self):
        self.assertEqual(format_srt_timestamp(1.234), "00:00:01,234")
        self.assertEqual(format_srt_timestamp(3661.007), "01:01:01,007")

    def test_extract_json_payload_from_code_fence(self):
        payload = extract_json_payload(
            "```json\n"
            '{"translations":[{"index":1,"translation":"你好"}]}\n'
            "```"
        )
        self.assertEqual(payload["translations"][0]["translation"], "你好")

    def test_merge_short_segments(self):
        segments = [
            SubtitleSegment(1, 0.0, 0.5, "Hello"),
            SubtitleSegment(2, 0.6, 1.1, "world"),
            SubtitleSegment(3, 2.0, 3.5, "This should stay separate."),
        ]
        merged = merge_short_segments(segments)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].text, "Hello world")
        self.assertEqual(merged[1].text, "This should stay separate.")

    def test_refresh_segments_analysis_marks_blocking_and_overlap(self):
        segments = [
            SubtitleSegment(
                1,
                0.0,
                1.2,
                "We have 3 major goals.",
                translated_text="我们有三个非常重要而且非常复杂的目标需要马上全部解释清楚",
                draft_translated_text="我们有三个非常重要而且非常复杂的目标需要马上全部解释清楚",
            ),
            SubtitleSegment(
                2,
                1.0,
                2.0,
                "Then we move on.",
                translated_text="然后继续。",
                draft_translated_text="然后继续。",
            ),
        ]
        analyzed = refresh_segments_analysis(segments)
        self.assertTrue(has_blocking_warnings(analyzed[0]))
        self.assertIn("too_long", analyzed[0].warnings)
        self.assertIn("digit_mismatch", analyzed[0].warnings)
        self.assertIn("overlap_next", analyzed[0].warnings)
        self.assertIn("overlap_previous", analyzed[1].warnings)

    def test_segments_json_round_trip_preserves_review_fields(self):
        temp_dir = Path("local/test_outputs/subtitle_utils")
        temp_dir.mkdir(parents=True, exist_ok=True)
        path = temp_dir / "segments.json"
        segments = refresh_segments_analysis(
            [
                SubtitleSegment(
                    1,
                    0.0,
                    1.5,
                    "Hello there.",
                    translated_text="你好。",
                    draft_translated_text="你好。",
                    approved=True,
                )
            ]
        )
        write_segments_json(segments, path)
        loaded = load_segments_json(path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].translated_text, "你好。")
        self.assertEqual(loaded[0].draft_translated_text, "你好。")
        self.assertTrue(loaded[0].approved)
        self.assertEqual(warning_summary(loaded[0]), "OK")

    def test_render_final_requires_all_segments_to_be_approved(self):
        job_dir = Path("local/test_outputs/render_gate")
        outputs_dir = job_dir / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)
        (outputs_dir / "review_metadata.json").write_text(
            json.dumps(
                {
                    "title": "gate",
                    "paths": {
                        "source_video_path": "dummy.mp4",
                        "source_audio_path": "dummy.wav",
                        "accompaniment_path": "dummy_bgm.wav",
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        config = YouTubeDubConfig(source_url="", moonshot_api_key="")
        segment = SubtitleSegment(
            1,
            0.0,
            1.2,
            "Hello.",
            translated_text="你好。",
            draft_translated_text="你好。",
            approved=False,
        )
        with self.assertRaisesRegex(ValueError, "approved"):
            YouTubeDubber().render_final(
                config,
                job_dir,
                segments=[segment],
                require_approval=True,
            )


if __name__ == "__main__":
    unittest.main()
