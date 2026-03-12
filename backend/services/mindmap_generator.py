from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import List

from rag.retriever import get_retriever
from services.llm import get_llm


class MindMapBranch(BaseModel):
    name: str = Field(description="Main branch name")
    subtopics: List[str] = Field(description="Important children under this branch")


class MindMapSchema(BaseModel):
    root: str = Field(description="Central theme of the document")
    branches: List[MindMapBranch] = Field(description="Main branches of the mind map")


def _escape_label(label: str) -> str:
    cleaned = " ".join(str(label or "").replace('"', "'").split()).strip()
    return cleaned or "Untitled"


def _build_mermaid_tree(root: str, branches: List[MindMapBranch]) -> str:
    lines = ["mindmap", f'  root(("{_escape_label(root)}"))']

    for branch in branches:
        lines.append(f'    "{_escape_label(branch.name)}"')
        for subtopic in branch.subtopics[:8]:
            lines.append(f'      "{_escape_label(subtopic)}"')

    return "\n".join(lines)


def is_valid_mindmap_data(content: str) -> bool:
    if not isinstance(content, str):
        return False

    normalized = content.strip()
    if not normalized.startswith("mindmap"):
        return False

    lines = [line.rstrip() for line in normalized.splitlines() if line.strip()]
    if len(lines) < 3:
        return False

    if not lines[1].strip().startswith('root(("') or not lines[1].strip().endswith('"))'):
        return False

    for line in lines[2:]:
        stripped = line.strip()
        if not stripped:
            continue
        if not (stripped.startswith('"') and stripped.endswith('"')):
            return False

    return True


def generate_mindmap_data(doc_id: str):
    retriever = get_retriever(k=15, doc_id=doc_id)
    docs = retriever.invoke("core concepts, section headings, and main topics")
    context_text = "\n\n".join([doc.page_content for doc in docs])

    llm = get_llm()
    parser = JsonOutputParser(pydantic_object=MindMapSchema)

    prompt_template = """
    You are an expert at summarizing study material into a mind map outline.

    Read the context and return a valid JSON object with:
    - "root": the overall title or central idea
    - "branches": 4 to 8 main branches
    - each branch should have a concise "name"
    - each branch should have 2 to 6 concise "subtopics"

    Keep labels short and readable.
    Do not include Markdown, Mermaid syntax, code fences, or explanations.

    Context:
    {context}
    """

    prompt = PromptTemplate(template=prompt_template, input_variables=["context"])
    chain = prompt | llm | parser

    try:
        response = chain.invoke({"context": context_text})
        root = response.get("root", "Study Material")
        raw_branches = response.get("branches", [])
        branches = [MindMapBranch(**branch) for branch in raw_branches if branch.get("name")]
        return _build_mermaid_tree(root, branches)
    except Exception as e:
        print(f"Error generating mind map: {e}")
        return 'mindmap\n  root(("Study Material"))\n    "Key Concepts"\n      "Review the uploaded content"'
