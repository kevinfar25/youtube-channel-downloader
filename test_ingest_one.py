#!/usr/bin/env python3
"""
Test ingestion with a single transcript file
"""

from pathlib import Path
from ingest_to_pinecone import TranscriptIngester

def main():
    # Get first transcript file
    transcripts_dir = Path("transcripts")
    files = list(transcripts_dir.glob("*.txt"))

    if not files:
        print("❌ No transcript files found")
        return

    test_file = files[0]
    print(f"🧪 Testing with: {test_file.name}\n")

    # Initialize ingester
    ingester = TranscriptIngester(
        index_name="youtube-transcripts-ed-lawrence",
        transcripts_dir="transcripts",
        chunk_size=500,
        chunk_overlap=50
    )

    # Ingest single file
    try:
        num_chunks = ingester.ingest_transcript(test_file)
        print(f"\n✅ Success! Created {num_chunks} chunks")
        print(f"🔍 Index stats: {ingester.index.describe_index_stats()}")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
