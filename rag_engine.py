from langchain_community.vectorstores import FAISS

def retrieve_docs(db, query, k=4):

    results = db.similarity_search_with_score(query, k=k)

    docs = [r[0] for r in results]
    scores = [r[1] for r in results]

    avg_score = sum(scores) / len(scores)

    context = "\n\n".join([d.page_content for d in docs])

    return context, docs, avg_score