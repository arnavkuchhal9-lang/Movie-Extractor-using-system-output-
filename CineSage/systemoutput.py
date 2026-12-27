from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import List, Optional

load_dotenv()

model = init_chat_model(
    "gemini-3.5-flash-lite",
    model_provider="google_genai"
)

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """Extract movie information from the given paragraph and fill in the following details in a structured format:
{format_instructions}"""
    ),
    ("human", "{paragraph}")
])

para = input("Enter the paragraph to extract information from: ")

# Fill prompt with both variables in one dictionary
final_prompt = prompt_template.invoke({
    "paragraph": para,
    "format_instructions": parser.get_format_instructions()
})

response = model.invoke(final_prompt)

print(response.content)

movie_data = parser.parse(response.content[0]["text"])

print(movie_data)
print(movie_data.model_dump_json(indent=4))  # Print the structured data in JSON format
    
    ## so we ahve make it machine friendly 
    
