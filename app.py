import os
import pickle
import streamlit as st

from src.rag.dataset import prepare_dataset
from src.rag.vectorstore import setup_vectorstore
from src.graph.builder import build_graph

st.set_page_config(page_title="Python Code Assistant", layout="centered")

st.title("Python Code Assistant")


@st.cache_resource
def get_data():
    tasks_path = "tasks.pkl"

    if os.path.exists(tasks_path) and os.path.getsize(tasks_path) > 0:
        try:
            with open(tasks_path, "rb") as f:
                tasks = pickle.load(f)
        except:
            os.remove(tasks_path)
            tasks = prepare_dataset()
            with open(tasks_path, "wb") as f:
                pickle.dump(tasks, f)
    else:
        tasks = prepare_dataset()
        with open(tasks_path, "wb") as f:
            pickle.dump(tasks, f)

    embeddings, vectorstore = setup_vectorstore(tasks)
    graph = build_graph()

    return embeddings, vectorstore, graph


embeddings, vectorstore, graph = get_data()

user_prompt = st.text_area("How can I help you with Python today?", height=250)

if st.button("Get Answer"):
    if not user_prompt.strip():
        st.warning("Please enter a task.")
    else:
        with st.spinner("Processing..."):

            state = {
                "input": user_prompt,
                "embeddings": embeddings,
                "vectorstore": vectorstore
            }

            result = graph.invoke(state)

            if result and "messages" in result:
                output = result["messages"][-1]["content"]

                st.success("Response generated!")

                if "def" in output:
                    st.code(output, language="python")
                    st.download_button("Download Code", output, file_name="code.py")
                else:
                    st.write(output)

            else:
                st.error("No response generated.")