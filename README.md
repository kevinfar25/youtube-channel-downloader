# YouTube Channel Downloader & Transcriber

Automatically download and transcribe all videos from any YouTube channel.

## Features

- ✅ Extracts all videos from a YouTube channel
- ✅ Tries to download existing YouTube captions first (fast & free)
- ✅ Falls back to Whisper transcription for videos without captions
- ✅ Creates individual text files for each video
- ✅ Progress tracking and error handling
- ✅ Skips already processed videos
- ✅ Limit processing to X latest videos for testing

## Installation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Install ffmpeg** (required by Whisper):
   ```bash
   # macOS
   brew install ffmpeg

   # Ubuntu/Debian
   sudo apt install ffmpeg

   # Windows (using chocolatey)
   choco install ffmpeg
   ```

## Usage

```bash
python downloader.py <CHANNEL_URL> [--limit N]
```

### Options

- `--limit N` or `-l N`: Process only the latest N videos (useful for testing)

### Examples

```bash
# Download all videos from a channel
python downloader.py https://www.youtube.com/@channelname

# Test with only the latest 5 videos
python downloader.py https://www.youtube.com/@channelname --limit 5

# Process the latest 10 videos
python downloader.py https://www.youtube.com/@channelname -l 10

# Using /c/ format
python downloader.py https://www.youtube.com/c/channelname

# Using channel ID
python downloader.py https://www.youtube.com/channel/UCxxxxxxxxx
```

## How It Works

1. **Discovers Videos**: Uses `yt-dlp` to extract all video URLs from the channel
2. **Gets Transcripts**:
   - First attempts to download existing YouTube captions (instant)
   - If unavailable, downloads audio and transcribes with Whisper
3. **Saves Files**: Creates individual `.txt` files in the `transcripts/` directory

## Output

Each transcript file contains:
- Video title
- Video URL
- Video ID
- Full transcript text

Files are saved to `transcripts/` with sanitized video titles as filenames.

## Configuration

### Whisper Model Size

In `downloader.py:145`, you can change the Whisper model for better accuracy:

```python
model = whisper.load_model("base")  # Options: tiny, base, small, medium, large
```

- `tiny`, `base`: Faster, less accurate
- `medium`, `large`: Slower, more accurate

### Output Directory

Change the output directory when creating the downloader:

```python
downloader = YouTubeChannelDownloader(channel_url, output_dir="my_transcripts")
```

## Performance

- Videos with existing captions: ~1-2 seconds per video
- Videos requiring Whisper transcription: ~1-5 minutes per video (depends on length and model size)

## Troubleshooting

**Error: "yt-dlp: command not found"**
- Make sure you've run `pip install -r requirements.txt`

**Error: "ffmpeg: command not found"**
- Install ffmpeg using the instructions above

**Transcription is slow**
- Use a smaller Whisper model (`tiny` or `base`)
- Most videos have existing captions, so Whisper is rarely needed

## License

MIT
