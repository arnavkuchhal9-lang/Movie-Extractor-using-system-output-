from dotenv import load_dotenv
load_dotenv()

import json
import streamlit as st
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

# Page setup
st.set_page_config(page_title="CineSage - Structured Extractor", page_icon="🎬")
st.title("🎬 CineSage: Movie Data Extractor")
st.caption("Paste any movie paragraph to get a validated, machine-friendly JSON output.")

# 1. Initialize model once and cache it
@st.cache_resource
def load_model():
    return init_chat_model(
        "gemini-3.5-flash-lite",
        model_provider="google_genai"
    )

model = load_model()

# 2. Define Pydantic Schema
class Movie(BaseModel):
    title: str = Field(description="Title of the movie")
    release_year: Optional[int] = Field(default=None, description="Release year if mentioned")
    genre: List[str] = Field(default_factory=list, description="List of genres")
    director: Optional[str] = Field(default=None, description="Director name if mentioned")
    cast: List[str] = Field(default_factory=list, description="List of main cast members")
    rating: Optional[float] = Field(default=None, description="IMDb or review rating if mentioned")
    summary: str = Field(description="Short summary of the plot")

# 3. Output Parser & Prompt Template
parser = PydanticOutputParser(pydantic_object=Movie)

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """Extract movie information from the given paragraph and fill in the following details in a structured format:
{format_instructions}"""
    ),
    ("human", "{paragraph}")
])

# 4. Chain (Prompt -> Model -> Pydantic Parser)
chain = prompt_template | model | parser

# 5. Multi-line UI Input
para = st.text_area(
    "Enter your movie paragraph:",
    height=180,
    placeholder="Paste a paragraph about a movie here..."
)

# 6. Extract Button
if st.button("Extract Structured Data", type="primary"):
    if not para.strip():
        st.warning("Please paste a paragraph first!")
    else:
        with st.spinner("Extracting & validating JSON..."):
            try:
                # Directly returns a validated Movie Pydantic object
                movie: Movie = chain.invoke({
                    "paragraph": para,
                    "format_instructions": parser.get_format_instructions()
                })
                movie_dict = movie.model_dump()

                # --- UI Card View ---
                st.subheader(f"🎥 {movie.title}")
                col1, col2, col3 = st.columns(3)
                col1.metric("Release Year", movie.release_year or "N/A")
                col2.metric("Rating", movie.rating or "N/A")
                col3.metric("Director", movie.director or "N/A")

                st.markdown(f"**Genre:** {', '.join(movie.genre) if movie.genre else 'N/A'}")
                st.markdown(f"**Cast:** {', '.join(movie.cast) if movie.cast else 'N/A'}")
                st.markdown(f"**Summary:** {movie.summary}")

                st.divider()

                # --- Machine-Friendly JSON View ---
                st.subheader("📦 Machine-Friendly JSON")
                st.json(movie_dict)

                # Download button
                st.download_button(
                    label="Download JSON",
                    data=json.dumps(movie_dict, indent=2),
                    file_name=f"{movie.title.lower().replace(' ', '_')}.json",
                    mime="application/json"
                )

            except Exception as e:
                st.error(f"Could not parse the model output into the Movie schema: {e}")