#!/usr/bin/env python3
"""
Clear all vectors from Pinecone index
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

def clear_index(index_name: str = "youtube-transcripts-ed-lawrence"):
    """Delete all vectors from the index"""
    api_key = os.getenv('PINECONE_API_KEY')
    if not api_key:
        raise ValueError("PINECONE_API_KEY not found")

    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)

    # Get stats before
    stats_before = index.describe_index_stats()
    print(f"📊 Index stats before: {stats_before['total_vector_count']} vectors")

    # Delete all vectors
    print(f"🗑️  Deleting all vectors from '{index_name}'...")
    index.delete(delete_all=True)

    # Get stats after
    stats_after = index.describe_index_stats()
    print(f"✅ Index cleared! {stats_after['total_vector_count']} vectors remaining")

if __name__ == "__main__":
    clear_index()
