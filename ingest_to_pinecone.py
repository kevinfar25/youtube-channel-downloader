#!/usr/bin/env python3
"""
Ingest YouTube transcripts into Pinecone vector database
Uses HuggingFace embeddings for cost-effective storage
"""

import os
import re
from pathlib import Path
from typing import List, Dict
import hashlib
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

class TranscriptIngester:
    def __init__(self,
                 index_name: str = "youtube-transcripts-ed-lawrence",
                 transcripts_dir: str = "transcripts",
                 chunk_size: int = 500,
                 chunk_overlap: int = 50):
        """
        Initialize the ingester

        Args:
            index_name: Pinecone index name
            transcripts_dir: Directory containing transcript files
            chunk_size: Number of words per chunk
            chunk_overlap: Number of words to overlap between chunks
        """
        self.transcripts_dir = Path(transcripts_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize HuggingFace embedding model
        print("📥 Loading HuggingFace embedding model...")
        self.embedding_model = SentenceTransformer('intfloat/e5-large-v2')
        self.embedding_dimension = 1024  # e5-large-v2 dimension

        # Initialize Pinecone
        print("🔌 Connecting to Pinecone...")
        api_key = os.getenv('PINECONE_API_KEY')
        if not api_key:
            raise ValueError("PINECONE_API_KEY not found in environment variables")

        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name

        # Create index if it doesn't exist
        self._setup_index()

    def _setup_index(self):
        """Create Pinecone index if it doesn't exist"""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]

        if self.index_name not in existing_indexes:
            print(f"📊 Creating new Pinecone index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=self.embedding_dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region='us-east-1'
                )
            )
        else:
            print(f"✅ Using existing Pinecone index: {self.index_name}")

        self.index = self.pc.Index(self.index_name)

    def parse_transcript_file(self, file_path: Path) -> Dict:
        """
        Parse a transcript file to extract metadata and content

        Returns:
            Dict with title, url, video_id, and text
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # Parse header
        metadata = {}
        text_start_idx = 0

        for i, line in enumerate(lines):
            if line.startswith('Title:'):
                metadata['title'] = line.replace('Title:', '').strip()
            elif line.startswith('URL:'):
                metadata['url'] = line.replace('URL:', '').strip()
            elif line.startswith('Video ID:'):
                metadata['video_id'] = line.replace('Video ID:', '').strip()
            elif line.startswith('==='):
                text_start_idx = i + 1
                break

        # Get transcript text
        transcript_text = ''.join(lines[text_start_idx:]).strip()
        metadata['text'] = transcript_text
        metadata['filename'] = file_path.name

        return metadata

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks based on word count

        Args:
            text: Full transcript text

        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []

        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk = ' '.join(chunk_words)
            if chunk.strip():
                chunks.append(chunk)

        return chunks

    def generate_chunk_id(self, video_id: str, chunk_index: int) -> str:
        """Generate a unique ID for a chunk"""
        return f"{video_id}_chunk_{chunk_index}"

    def ingest_transcript(self, file_path: Path) -> int:
        """
        Ingest a single transcript file into Pinecone

        Returns:
            Number of chunks created
        """
        # Parse file
        metadata = self.parse_transcript_file(file_path)

        # Chunk text
        chunks = self.chunk_text(metadata['text'])

        if not chunks:
            print(f"  ⚠️  No chunks created for {metadata['title']}")
            return 0

        # Generate embeddings
        print(f"  🔢 Generating embeddings for {len(chunks)} chunks...")
        # Prefix for e5 models to improve performance
        prefixed_chunks = [f"passage: {chunk}" for chunk in chunks]
        embeddings = self.embedding_model.encode(prefixed_chunks, show_progress_bar=False)

        # Prepare vectors for Pinecone
        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = self.generate_chunk_id(metadata['video_id'], i)

            vectors.append({
                'id': chunk_id,
                'values': embedding.tolist(),
                'metadata': {
                    'title': metadata['title'],
                    'url': metadata['url'],
                    'video_id': metadata['video_id'],
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'text': chunk[:1000]  # Limit to 1000 chars for metadata
                }
            })

        # Upload to Pinecone in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)

        return len(chunks)

    def ingest_all(self):
        """Ingest all transcript files from the transcripts directory"""
        transcript_files = list(self.transcripts_dir.glob('*.txt'))

        if not transcript_files:
            print(f"❌ No transcript files found in {self.transcripts_dir}")
            return

        print(f"\n🚀 Starting ingestion of {len(transcript_files)} transcripts\n")

        total_chunks = 0
        successful = 0

        for i, file_path in enumerate(transcript_files, 1):
            try:
                print(f"[{i}/{len(transcript_files)}] 📹 Processing: {file_path.name}")
                num_chunks = self.ingest_transcript(file_path)
                total_chunks += num_chunks
                successful += 1
                print(f"  ✅ Created {num_chunks} chunks\n")

            except Exception as e:
                print(f"  ❌ Error: {e}\n")
                continue

        print(f"\n✨ Ingestion Complete!")
        print(f"📊 Successfully processed: {successful}/{len(transcript_files)} files")
        print(f"📦 Total chunks created: {total_chunks}")
        print(f"🔍 Index stats: {self.index.describe_index_stats()}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Ingest YouTube transcripts into Pinecone")
    parser.add_argument(
        '--index-name',
        default='youtube-transcripts-ed-lawrence',
        help='Pinecone index name (default: youtube-transcripts-ed-lawrence)'
    )
    parser.add_argument(
        '--transcripts-dir',
        default='transcripts',
        help='Directory containing transcript files (default: transcripts)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=500,
        help='Number of words per chunk (default: 500)'
    )
    parser.add_argument(
        '--chunk-overlap',
        type=int,
        default=50,
        help='Number of words to overlap (default: 50)'
    )

    args = parser.parse_args()

    # Check for API key
    if not os.getenv('PINECONE_API_KEY'):
        print("\n❌ Error: PINECONE_API_KEY not found!")
        print("\nPlease create a .env file with:")
        print("PINECONE_API_KEY=your_api_key_here")
        return

    ingester = TranscriptIngester(
        index_name=args.index_name,
        transcripts_dir=args.transcripts_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )

    ingester.ingest_all()


if __name__ == "__main__":
    main()
