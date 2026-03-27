class CodeRAGPipeline:
    def __init__(self, embeddings, vectorstore):
        self.embeddings = embeddings
        self.vectorstore = vectorstore

    def retrieve_similar_tasks(self, query, k=3):
        query_embedding = self.embeddings.embed_query(query)
        return self.vectorstore.similarity_search_by_vector(query_embedding, k=k)

    def format_prompt(self, query, docs):
        examples = ""
        for doc in docs:
            examples += f"# Task:\n{doc.page_content}\n{doc.metadata['solution']}\n\n"

        return (
            "# Use examples below to solve the new task:\n\n"
            f"{examples}"
            f"# New Task:\n{query}\n# Solution:\n"
        )