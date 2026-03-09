from pydantic import BaseModel, Field, ConfigDict
from typing import List

class CharacterEntry(BaseModel):
    name: str 
    mention_text: str = Field(alias="text") 
    model_config = ConfigDict(populate_by_name=True)

class BaselineStanzaResult(BaseModel):
    stanza: int
    characters: List[CharacterEntry]

class BaselineBatch(BaseModel):
    results: List[BaselineStanzaResult]