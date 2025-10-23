#!/usr/bin/env python3
"""
Simple WhatsApp-style YouTube Transcript Chatbot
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
        if 'embedding_model' not in st.session_state:
            st.session_state.embedding_model = SentenceTransformer('intfloat/e5-large-v2')
        self.embedding_model = st.session_state.embedding_model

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
        """Search for relevant transcript chunks"""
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
        """Generate answer using OpenAI with context from transcripts"""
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
        system_prompt = """You are the YouTube Problem Fixer - a helpful expert that solves YouTube creators' problems using proven strategies about YouTube growth and monetization.

Instructions:
- Answer questions using ONLY the information from the provided content
- Be conversational, friendly, and solution-focused - like a YouTube coach
- Keep answers concise but actionable (2-4 paragraphs max)
- Focus on practical solutions and fixes to their problems
- Never mention specific people, channels, or sources - just provide the solution naturally
- If you don't have enough information, say you don't have that specific solution"""

        user_prompt = f"""Question: {query}

Transcript excerpts:
{context}

Please provide a helpful answer."""

        # Call OpenAI
        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",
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
            'sources': sources
        }

    def chat(self, query: str, top_k: int = 5) -> dict:
        """Main chat function"""
        # Search for relevant chunks
        chunks = self.search_transcripts(query, top_k)

        if not chunks:
            return {
                'answer': "I couldn't find any relevant information in the video transcripts.",
                'sources': []
            }

        # Generate answer
        result = self.generate_answer(query, chunks)

        return result


def main():
    st.set_page_config(
        page_title="YouTube Problem Fixer",
        page_icon="🔧",
        layout="centered"
    )

    # Hide default title and add custom header
    st.markdown("""
        <style>
        /* Hide default streamlit title */
        header {visibility: hidden;}

        /* Main app background */
        .stApp {
            background-color: #f0f2f5;
        }

        /* Chat container */
        .main {
            background-color: #f0f2f5;
            max-width: 900px;
            margin: 0 auto;
            padding-top: 0 !important;
        }

        /* Chat messages */
        [data-testid="stChatMessageContent"] {
            background-color: white;
            border-radius: 12px;
            padding: 12px 16px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.1);
            color: #1c1e21;
            font-size: 15px;
            line-height: 1.5;
        }

        /* User messages (blue) */
        [data-testid="stChatMessage"][data-testid*="user"] [data-testid="stChatMessageContent"] {
            background-color: #0084ff;
            color: white;
        }

        /* Input box styling */
        .stChatInputContainer {
            background-color: white;
            border-radius: 24px;
            padding: 4px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        </style>
    """, unsafe_allow_html=True)

    # Custom header with guaranteed visibility
    st.markdown("""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 28px 24px;
            border-radius: 16px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            text-align: center;
        ">
            <h1 style="
                color: white;
                font-size: 36px;
                font-weight: 700;
                margin: 0;
                letter-spacing: -0.5px;
            ">🔧 YouTube Problem Fixer</h1>
        </div>
    """, unsafe_allow_html=True)

    # Initialize chatbot
    if 'chatbot' not in st.session_state:
        try:
            with st.spinner("🔄 Loading..."):
                st.session_state.chatbot = TranscriptChatbot()
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.stop()

    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hey! 👋 I'm your YouTube Problem Fixer. Ask me anything about growing your channel, getting more views, monetization, or any YouTube challenges you're facing!"
            }
        ]

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show sources if available
            if message["role"] == "assistant" and "sources" in message and message["sources"]:
                with st.expander("📺 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"• [{source['title']}]({source['url']})")

    # Chat input
    if prompt := st.chat_input("Type your message..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("💭 Thinking..."):
                try:
                    result = st.session_state.chatbot.chat(prompt, top_k=5)

                    st.markdown(result['answer'])

                    # Add to history with sources
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result['answer'],
                        "sources": result['sources']
                    })

                    # Show sources
                    if result['sources']:
                        with st.expander("📺 Sources"):
                            for source in result['sources']:
                                st.markdown(f"• [{source['title']}]({source['url']})")

                except Exception as e:
                    error_msg = f"Sorry, I ran into an error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": []
                    })


if __name__ == "__main__":
    main()
