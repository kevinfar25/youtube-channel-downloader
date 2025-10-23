# YouTube Transcript Chatbot

Ask questions about YouTube channel content using AI-powered semantic search.

## Architecture

```
User Question
  ↓
HuggingFace Embeddings (Free)
  ↓
Pinecone Vector Search
  ↓
OpenAI GPT-4 Answer Synthesis
  ↓
Answer + Source Videos
```

## Features

- 🔍 **Semantic Search** - Find relevant content across all videos
- 🤖 **AI Answers** - Get coherent answers synthesized from multiple videos
- 📺 **Source Attribution** - See which videos the answer came from
- 💰 **Cost Efficient** - Uses free HuggingFace embeddings, only pays for OpenAI answers (~$0.01/question)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements-chatbot.txt
```

### 2. Set Up Environment Variables

Create a `.env` file:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```
PINECONE_API_KEY=your_pinecone_api_key
OPENAI_API_KEY=your_openai_api_key
```

**Get API Keys:**
- Pinecone: https://www.pinecone.io/ (Free tier available)
- OpenAI: https://platform.openai.com/api-keys

### 3. Ingest Transcripts

Upload your transcripts to Pinecone:

```bash
# Ingest all transcripts
python ingest_to_pinecone.py

# Custom options
python ingest_to_pinecone.py \
  --index-name my-index \
  --transcripts-dir ./transcripts \
  --chunk-size 500 \
  --chunk-overlap 50
```

**What this does:**
- Reads all `.txt` files from `transcripts/` directory
- Splits each transcript into chunks (default: 500 words)
- Generates embeddings using HuggingFace (free)
- Uploads to Pinecone with metadata (title, URL, video ID)

**Expected output:**
```
📥 Loading HuggingFace embedding model...
🔌 Connecting to Pinecone...
✅ Using existing Pinecone index: youtube-transcripts

🚀 Starting ingestion of 98 transcripts

[1/98] 📹 Processing: How To Make Money on YouTube.txt
  🔢 Generating embeddings for 45 chunks...
  ✅ Created 45 chunks

...

✨ Ingestion Complete!
📊 Successfully processed: 98/98 files
📦 Total chunks created: 4,521
```

### 4. Run the Chatbot

```bash
streamlit run chatbot.py
```

Open your browser to http://localhost:8501

## Usage

### Ask Questions

Type any question about the channel content:

- "How do I make money on YouTube without going viral?"
- "What are the best strategies for growing a channel?"
- "How can businesses use YouTube?"

### Get Answers

The chatbot will:
1. Search for relevant transcript chunks
2. Synthesize an answer using GPT-4
3. Show source videos with timestamps

### Example

**Question:** "How do I make money on YouTube?"

**Answer:**
```
Based on Ed Lawrence's content, there are several ways to make
money on YouTube without needing millions of views:

1. Sell Your Own Products - He made $90,000 from just 900 views
   by selling digital products

2. Affiliate Marketing - Recommend products and earn commissions

3. High-Intent Content - Focus on keywords where viewers are ready
   to buy, not just viral content

Source: "How A YouTuber Made $90,000 From 900 Views"
```

## Cost Breakdown

### One-time Setup (Ingestion)
- HuggingFace embeddings: **FREE**
- Pinecone storage: **FREE** (up to 100K vectors on free tier)

### Per Query
- HuggingFace search: **FREE**
- OpenAI GPT-4 Mini: **~$0.01 per question**

**Total for 100 questions: ~$1.00**

## Customization

### Change Number of Sources

In the Streamlit UI, use the slider to adjust how many transcript chunks to use (3-10).

More sources = more context but higher cost.

### Use Different Models

**Embedding Model** (in both `ingest_to_pinecone.py` and `chatbot.py`):
```python
# Current: intfloat/e5-large-v2 (1024 dimensions)
# Alternatives:
# - intfloat/e5-base-v2 (768 dimensions, faster)
# - BAAI/bge-large-en-v1.5 (1024 dimensions, good quality)
```

**LLM Model** (in `chatbot.py`):
```python
# Current: gpt-4o-mini (~$0.01/query)
# Alternatives:
# - gpt-4o (~$0.03/query, best quality)
# - gpt-3.5-turbo (~$0.002/query, cheaper)
```

### Adjust Chunk Size

Larger chunks = more context but fewer results:

```bash
python ingest_to_pinecone.py --chunk-size 1000 --chunk-overlap 100
```

## Troubleshooting

### "PINECONE_API_KEY not found"
- Make sure you created a `.env` file
- Check that the key is correct (no extra spaces)

### "No transcript files found"
- Make sure transcripts are in the `transcripts/` directory
- Check that files end with `.txt`

### Poor search results
- Try increasing `--chunk-size` when ingesting
- Increase number of sources in the chatbot UI
- Make questions more specific

### High costs
- Switch to `gpt-3.5-turbo` instead of `gpt-4o-mini`
- Reduce number of sources
- Use smaller chunks

## Advanced: Update Index

To add new transcripts without re-ingesting everything:

```bash
# Download new transcripts
python downloader.py https://www.youtube.com/@channel --limit 5

# Ingest only new ones
python ingest_to_pinecone.py
```

The script will skip videos already in Pinecone (based on video ID).

## Tech Stack

- **Embeddings**: HuggingFace `intfloat/e5-large-v2`
- **Vector DB**: Pinecone (serverless)
- **LLM**: OpenAI GPT-4o-mini
- **UI**: Streamlit
- **Language**: Python 3.9+

## License

MIT
