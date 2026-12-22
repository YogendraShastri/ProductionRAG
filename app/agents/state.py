from pydantic import BaseModel, Field
from typing import Annotated, List
import operator


class AgentState(BaseModel):
    messages: Annotated[List[dict], operator.add, Field(description="conversation history with the user")]
    current_query: Annotated[str, Field(description="query asked by the user", examples=['Hi', 'How are u'])]
    documents: Annotated[List[str], Field(description="retrived documents from vector database")]
    plan: Annotated[List[str], Field(description="execution plan given by the planner node")]
    status: Annotated[str, Field(description="status")]
    final_answer: Annotated[str, Field(description="answer returned by the agent")]