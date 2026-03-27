from datasets import load_dataset
from langchain.docstore.document import Document

def prepare_dataset():
    data = load_dataset("openai_humaneval")["test"]
    return [
        Document(
            page_content=example["prompt"],
            metadata={
                "task_id": example["task_id"],
                "solution": example["canonical_solution"]
            }
        )
        for example in data
    ]