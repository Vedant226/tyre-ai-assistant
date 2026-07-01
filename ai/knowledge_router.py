"""
Knowledge Router

Determines whether a knowledge question
can be answered directly from the glossary
or requires RAG retrieval.
"""

from tyre_glossary import TYRE_GLOSSARY


def determine_knowledge_source(query: str) -> str:
    """
    Returns:
        "glossary"
        "rag"
    """

    q = query.lower()

    # ----------------------------
    # Exact glossary terms
    # ----------------------------

    for term in TYRE_GLOSSARY.keys():

        if term.lower() in q:
            return "glossary"

    # ----------------------------
    # Otherwise use RAG
    # ----------------------------

    return "rag"