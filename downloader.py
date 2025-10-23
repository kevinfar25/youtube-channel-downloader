#!/usr/bin/env python3
"""
YouTube Channel Video Downloader & Transcriber
Downloads all videos from a YouTube channel and creates text transcripts.
"""

import os
import sys
import json
import re
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Optional


class YouTubeChannelDownloader:
    def __init__(self, channel_url: str, output_dir: str = "transcripts"):
        self.channel_url = channel_url
        self.output_dir = Path(output_dir)
        self.downloads_dir = Path("downloads")

        # Create output directories
        self.output_dir.mkdir(exist_ok=True)
        self.downloads_dir.mkdir(exist_ok=True)

    def get_channel_videos(self) -> List[Dict]:
        """Extract all video URLs and metadata from a channel."""
        print(f"📡 Fetching videos from channel: {self.channel_url}")

        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-json",
            "--no-warnings",
            self.channel_url
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            videos = []

            for line in result.stdout.strip().split('\n'):
                if line:
                    video_data = json.loads(line)
                    videos.append({
                        'id': video_data.get('id'),
                        'title': video_data.get('title'),
                        'url': f"https://www.youtube.com/watch?v={video_data.get('id')}"
                    })

            print(f"✅ Found {len(videos)} videos")
            return videos

        except subprocess.CalledProcessError as e:
            print(f"❌ Error fetching channel videos: {e.stderr}")
            sys.exit(1)

    def sanitize_filename(self, filename: str) -> str:
        """Clean filename to be filesystem-safe."""
        # Remove or replace invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            filename = filename.replace(char, '_')

        # Limit length
        return filename[:200]

    def try_download_captions(self, video_url: str, video_id: str) -> Optional[str]:
        """Attempt to download existing YouTube captions."""
        output_path = self.downloads_dir / f"{video_id}"

        cmd = [
            "yt-dlp",
            "--write-auto-subs",
            "--write-subs",
            "--sub-lang", "en",
            "--sub-format", "vtt",
            "--skip-download",
            "--output", str(output_path),
            "--no-warnings",
            video_url
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)

            # Look for the subtitle file
            for ext in ['.en.vtt', '.en-US.vtt', '.en-GB.vtt']:
                caption_file = Path(f"{output_path}{ext}")
                if caption_file.exists():
                    return self.parse_vtt(caption_file)

            return None

        except subprocess.CalledProcessError:
            return None

    def parse_vtt(self, vtt_file: Path) -> str:
        """Parse VTT subtitle file and extract text."""
        with open(vtt_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Remove WEBVTT header and metadata
        lines = content.split('\n')
        text_lines = []

        for line in lines:
            line = line.strip()
            # Skip WEBVTT header, timestamps, cue identifiers, and empty lines
            if (line and
                not line.startswith('WEBVTT') and
                not '-->' in line and
                not line.startswith('Kind:') and
                not line.startswith('Language:') and
                not line.isdigit()):

                # Remove timestamp tags like <00:00:00.400>
                line = re.sub(r'<[\d:.]+>', '', line)
                # Remove HTML-like tags like <c>, </c>, <i>, </i>
                line = re.sub(r'</?[a-z]>', '', line)
                # Remove any remaining angle brackets content
                line = re.sub(r'<[^>]+>', '', line)

                if line:  # Only add non-empty lines after cleaning
                    text_lines.append(line)

        # Join lines and clean up extra spaces
        transcript = ' '.join(text_lines)
        transcript = re.sub(r'\s+', ' ', transcript).strip()

        # Remove repetitions (VTT files often repeat phrases for timing)
        # Split into words and remove consecutive duplicate sequences
        words = transcript.split()
        deduped = []
        i = 0

        while i < len(words):
            # Try to find repetition patterns (check for sequences of 5-50 words)
            found_repeat = False
            for length in range(min(50, len(words) - i), 4, -1):
                if i + length * 2 <= len(words):
                    seq1 = ' '.join(words[i:i+length])
                    seq2 = ' '.join(words[i+length:i+length*2])
                    if seq1 == seq2:
                        # Found repetition, add once and skip ahead
                        deduped.extend(words[i:i+length])
                        i += length * 2
                        # Skip additional repeats of same sequence
                        while i + length <= len(words) and ' '.join(words[i:i+length]) == seq1:
                            i += length
                        found_repeat = True
                        break

            if not found_repeat:
                deduped.append(words[i])
                i += 1

        transcript = ' '.join(deduped)

        # Delete the VTT file after parsing
        vtt_file.unlink()

        return transcript

    def transcribe_with_whisper(self, video_url: str, video_id: str) -> str:
        """Download audio and transcribe using Whisper."""
        print(f"  🎤 Transcribing with Whisper (no captions available)...")

        audio_file = self.downloads_dir / f"{video_id}.m4a"

        # Download audio only
        cmd = [
            "yt-dlp",
            "-f", "bestaudio",
            "--extract-audio",
            "--audio-format", "m4a",
            "--output", str(audio_file),
            "--no-warnings",
            video_url
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Error downloading audio: {e.stderr}")
            return ""

        # Transcribe with Whisper
        try:
            import whisper
            model = whisper.load_model("base")  # Use "small", "medium", or "large" for better accuracy
            result = model.transcribe(str(audio_file))
            transcript = result["text"]

            # Delete audio file after transcription
            audio_file.unlink()

            return transcript

        except Exception as e:
            print(f"  ❌ Error transcribing: {e}")
            # Clean up audio file on error
            if audio_file.exists():
                audio_file.unlink()
            return ""

    def process_video(self, video: Dict) -> bool:
        """Process a single video: get transcript and save to file."""
        video_id = video['id']
        video_title = video['title']
        video_url = video['url']

        print(f"\n📹 Processing: {video_title}")

        # Create output filename
        safe_title = self.sanitize_filename(video_title)
        output_file = self.output_dir / f"{safe_title}.txt"

        # Skip if already processed
        if output_file.exists():
            print(f"  ⏭️  Already exists, skipping")
            return True

        # Try to get existing captions first
        print(f"  📝 Checking for existing captions...")
        transcript = self.try_download_captions(video_url, video_id)

        # If no captions, transcribe with Whisper
        if not transcript:
            transcript = self.transcribe_with_whisper(video_url, video_id)
        else:
            print(f"  ✅ Found existing captions")

        if not transcript:
            print(f"  ⚠️  No transcript available")
            return False

        # Save transcript to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Title: {video_title}\n")
            f.write(f"URL: {video_url}\n")
            f.write(f"Video ID: {video_id}\n")
            f.write(f"\n{'='*80}\n\n")
            f.write(transcript)

        print(f"  ✅ Saved to: {output_file.name}")
        return True

    def run(self, limit: Optional[int] = None):
        """Main execution method."""
        print("🚀 YouTube Channel Downloader & Transcriber\n")

        # Get all videos from channel
        videos = self.get_channel_videos()

        if not videos:
            print("❌ No videos found")
            return

        # Apply limit if specified (get latest X videos)
        if limit and limit > 0:
            videos = videos[:limit]
            print(f"⚡ Processing only the latest {len(videos)} videos\n")

        # Process each video
        success_count = 0
        for i, video in enumerate(videos, 1):
            print(f"\n[{i}/{len(videos)}]", end=" ")
            if self.process_video(video):
                success_count += 1

        print(f"\n\n✨ Complete! Successfully processed {success_count}/{len(videos)} videos")
        print(f"📂 Transcripts saved to: {self.output_dir.absolute()}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and transcribe all videos from a YouTube channel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python downloader.py https://www.youtube.com/@channelname
  python downloader.py https://www.youtube.com/@channelname --limit 5
  python downloader.py https://www.youtube.com/c/channelname --limit 10
        """
    )

    parser.add_argument(
        "channel_url",
        help="YouTube channel URL (@username, /c/name, or /channel/ID format)"
    )

    parser.add_argument(
        "-l", "--limit",
        type=int,
        metavar="N",
        help="Process only the latest N videos (useful for testing)"
    )

    args = parser.parse_args()

    downloader = YouTubeChannelDownloader(args.channel_url)
    downloader.run(limit=args.limit)


if __name__ == "__main__":
    main()
