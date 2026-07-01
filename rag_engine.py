from langchain_community.document_loaders import (
    PyPDFDirectoryLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import (
    Chroma
)

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from rank_bm25 import BM25Okapi
from functools import lru_cache
import numpy as np


# -------------------------------
# PATHS
# -------------------------------
PDF_FOLDER = (
    "knowledge_base/tyre_docs"
)

CHROMA_PATH = (
    "chroma_db"
)


# -------------------------------
# LOAD EMBEDDINGS
# ONLY WHEN NEEDED
# -------------------------------
@lru_cache(maxsize=1)
def get_embeddings():
    # Cached: the MiniLM model is loaded once per process. Previously it
    # was re-instantiated on every search_knowledge() call (~tens of
    # seconds each), which was the single largest latency source.
    return (
        HuggingFaceEmbeddings(
            model_name=
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    )


@lru_cache(maxsize=1)
def get_vector_db():
    # Cached Chroma client — reuse the open connection across calls
    # instead of re-opening the persisted store every search.
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embeddings()
    )


# -------------------------------
# LOAD DOCUMENTS
# -------------------------------
def load_documents():

    loader = (
        PyPDFDirectoryLoader(
            PDF_FOLDER
        )
    )

    documents = loader.load()

    return documents


# -------------------------------
# SPLIT DOCUMENTS
# -------------------------------
def split_documents(documents):

    splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )
    )

    chunks = splitter.split_documents(
        documents
    )

    return chunks


# -------------------------------
# CREATE VECTOR DATABASE
# -------------------------------
def create_vector_db():

    documents = (
        load_documents()
    )

    chunks = (
        split_documents(
            documents
        )
    )

    embeddings = (
        get_embeddings()
    )

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=
        CHROMA_PATH
    )

    print(
        "✅ Tyre knowledge base created!"
    )


# -------------------------------
# QUERY EXPANSION
# -------------------------------
def expand_query(query):

    query_map = {

        "nsd":
        """
        non skid depth
        tread depth
        tyre wear
        groove depth
        """,

        "shoulder wear":
        """
        shoulder wear
        uneven tyre wear
        edge wear
        """,

        "center wear":
        """
        center wear
        over inflation
        middle tread wear
        """,

        "radial":
        """
        radial tyre
        tyre construction
        radial vs bias tyre
        """,

        "nylon":
        """
        nylon tyre
        bias tyre
        tyre construction
        """
    }

    lower_query = (
        query.lower()
    )

    for key, value in (
        query_map.items()
    ):

        if key in lower_query:
            return value

    return query


# -------------------------------
# SEARCH KNOWLEDGE
# -------------------------------
def search_knowledge(query):

    db = get_vector_db()

    expanded_query = (
        expand_query(query)
    )

    # ---------------------------
    # VECTOR SEARCH
    # ---------------------------
    vector_results = (
        db.similarity_search_with_score(
            expanded_query,
            k=4
        )
    )

    texts = []

    for doc, score in (
        vector_results
    ):

        if score < 1.3:

            content = (
                doc.page_content
                .replace("\n", " ")
                .strip()
            )

            if len(content) > 80:

                texts.append(
                    content
                )

    # ---------------------------
    # FALLBACK
    # ---------------------------
    if not texts:

        for doc, _ in (
            vector_results[:2]
        ):

            texts.append(
                doc.page_content
            )

    # No matches at all — avoid an empty BM25 corpus (which raises).
    if not texts:
        return (
            "No reliable tyre "
            "knowledge found."
        )

    # ---------------------------
    # BM25 RE-RANKING
    # ---------------------------
    tokenized_docs = [

        text.lower().split()

        for text in texts
    ]

    bm25 = BM25Okapi(
        tokenized_docs
    )

    tokenized_query = (
        expanded_query
        .lower()
        .split()
    )

    scores = (
        bm25.get_scores(
            tokenized_query
        )
    )

    ranked_idx = (
        np.argsort(
            scores
        )[::-1]
    )

    final_chunks = []

    for idx in (
        ranked_idx[:2]
    ):

        final_chunks.append(
            texts[idx]
        )

    context = (
        "\n\n".join(
            final_chunks
        )
    )

    # ---------------------------
    # CONFIDENCE CHECK
    # ---------------------------
    if len(
        context.strip()
    ) < 50:

        return (
            "No reliable tyre "
            "knowledge found."
        )

    return context

if __name__ == "__main__":
    create_vector_db()
