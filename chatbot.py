#!/usr/bin/env python3
"""
YouTube Transcript Chatbot
Searches Pinecone with HuggingFace embeddings, answers with OpenAI
"""

import os
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from openai import OpenAI

# Load environment variables
load_dotenv()

class TranscriptChatbot:
    def __init__(self, index_name: str = "youtube-transcripts-ed-lawrence"):
        """Initialize the chatbot"""
        # Initialize HuggingFace embedding model (same as ingestion)
        self.embedding_model = SentenceTransformer('intfloat/e5-large-v2')

        # Initialize Pinecone
        pinecone_api_key = os.getenv('PINECONE_API_KEY')
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY not found in environment variables")

        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index = self.pc.Index(index_name)

        # Initialize OpenAI
        openai_api_key = os.getenv('OPENAI_API_KEY')
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        self.openai_client = OpenAI(api_key=openai_api_key)

    def search_transcripts(self, query: str, top_k: int = 5):
        """
        Search for relevant transcript chunks

        Args:
            query: User's question
            top_k: Number of results to return

        Returns:
            List of matching chunks with metadata
        """
        # Generate query embedding with e5 prefix
        query_embedding = self.embedding_model.encode(f"query: {query}")

        # Search Pinecone
        results = self.index.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            include_metadata=True
        )

        return results['matches']

    def generate_answer(self, query: str, context_chunks: list) -> dict:
        """
        Generate answer using OpenAI with context from transcripts

        Args:
            query: User's question
            context_chunks: Relevant transcript chunks from Pinecone

        Returns:
            Dict with answer and sources
        """
        # Build context from chunks
        context_parts = []
        sources = []

        for i, chunk in enumerate(context_chunks):
            metadata = chunk['metadata']
            context_parts.append(
                f"[Source {i+1}] {metadata['title']}\n{metadata['text']}\n"
            )

            # Track unique sources
            source_info = {
                'title': metadata['title'],
                'url': metadata['url'],
                'score': chunk['score']
            }
            if source_info not in sources:
                sources.append(source_info)

        context = "\n".join(context_parts)

        # Create prompt for OpenAI
        system_prompt = """You are a helpful assistant that answers questions based on YouTube video transcripts.

Instructions:
- Answer the question using ONLY the information from the provided transcript excerpts
- Be specific and cite which video the information comes from
- If the transcripts don't contain enough information to answer, say so
- Keep answers concise but informative
- Use a conversational, helpful tone"""

        user_prompt = f"""Question: {query}

Transcript excerpts:
{context}

Please provide a helpful answer based on the above transcripts."""

        # Call OpenAI
        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",  # Using mini for cost efficiency
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )

        answer = response.choices[0].message.content

        return {
            'answer': answer,
            'sources': sources,
            'context_chunks': context_chunks
        }

    def chat(self, query: str, top_k: int = 5) -> dict:
        """
        Main chat function

        Args:
            query: User's question
            top_k: Number of context chunks to use

        Returns:
            Dict with answer and sources
        """
        # Search for relevant chunks
        chunks = self.search_transcripts(query, top_k)

        if not chunks:
            return {
                'answer': "I couldn't find any relevant information in the transcripts.",
                'sources': [],
                'context_chunks': []
            }

        # Generate answer
        result = self.generate_answer(query, chunks)

        return result


def main():
    st.set_page_config(
        page_title="YouTube Transcript Chat",
        page_icon="🎥",
        layout="wide"
    )

    st.title("🎥 YouTube Transcript Chatbot")
    st.markdown("Ask questions about the YouTube channel content!")

    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        try:
            with st.spinner("Loading chatbot..."):
                st.session_state.chatbot = TranscriptChatbot()
            st.success("✅ Chatbot ready!")
        except Exception as e:
            st.error(f"❌ Error initializing chatbot: {e}")
            st.stop()

    # Chat interface
    with st.form("chat_form"):
        query = st.text_input(
            "Ask a question:",
            placeholder="e.g., How do I make money on YouTube without going viral?"
        )

        col1, col2 = st.columns([1, 5])
        with col1:
            submit = st.form_submit_button("Ask", use_container_width=True)
        with col2:
            num_sources = st.slider("Number of sources", 3, 10, 5)

    if submit and query:
        with st.spinner("Searching transcripts and generating answer..."):
            try:
                result = st.session_state.chatbot.chat(query, top_k=num_sources)

                # Display answer
                st.markdown("### 💬 Answer")
                st.markdown(result['answer'])

                # Display sources
                if result['sources']:
                    st.markdown("### 📺 Sources")
                    for i, source in enumerate(result['sources'], 1):
                        with st.expander(f"{i}. {source['title']} (Relevance: {source['score']:.2%})"):
                            st.markdown(f"🔗 [Watch Video]({source['url']})")

                # Show raw context (optional, for debugging)
                with st.expander("🔍 View Context Chunks (Debug)"):
                    for i, chunk in enumerate(result['context_chunks'], 1):
                        st.markdown(f"**Chunk {i}** (Score: {chunk['score']:.3f})")
                        st.text(chunk['metadata']['text'][:500] + "...")
                        st.divider()

            except Exception as e:
                st.error(f"❌ Error: {e}")

    # Sidebar
    with st.sidebar:
        st.markdown("## ℹ️ About")
        st.markdown("""
        This chatbot searches through YouTube video transcripts using:
        - **HuggingFace** embeddings for search
        - **OpenAI GPT-4** for answer generation
        - **Pinecone** vector database
        """)

        st.markdown("## 📊 Index Stats")
        try:
            stats = st.session_state.chatbot.index.describe_index_stats()
            st.metric("Total Vectors", stats.total_vector_count)
        except:
            st.write("Unable to load stats")

        st.markdown("## 💡 Example Questions")
        st.markdown("""
        - How do I make money on YouTube?
        - What are the best strategies for growing a channel?
        - How can I sell products on YouTube?
        - What mistakes do YouTubers make?
        """)


if __name__ == "__main__":
    main()
