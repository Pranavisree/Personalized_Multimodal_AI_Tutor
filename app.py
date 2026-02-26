import streamlit as st
from rag_engine import process_pdf, create_vector_db, get_llm_chain
from image_gen import get_image_generator, generate_diagram

st.set_page_config(page_title="Personalized Multimodal AI Tutor", layout="wide")

st.title("📚 Personalized Multimodal AI Tutor")
st.markdown("Upload a PDF and ask questions about it.")

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "image_pipe" not in st.session_state:
    st.session_state.image_pipe = None

# Sidebar
with st.sidebar:
    st.header("Upload Study Material")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file:
        if st.button("Process PDF"):
            with st.spinner("Processing PDF..."):
                text = process_pdf(uploaded_file)
                vector_store = create_vector_db(text)
                if vector_store:
                    st.session_state.qa_chain = get_llm_chain(vector_store)
                    st.success("PDF processed successfully!")
                else:
                    st.error("Failed to process PDF.")

    st.header("Image Generation")
    if st.button("Load Image Model"):
        with st.spinner("Loading Stable Diffusion (slow on CPU)..."):
            st.session_state.image_pipe = get_image_generator()
        st.success("Image model loaded!")

# Chat
question = st.text_input("Ask a question")

if question:
    if st.session_state.qa_chain:
        with st.spinner("Thinking..."):
            result = st.session_state.qa_chain({"query": question})
            answer = result["result"]
            st.write("### Answer")
            st.write(answer)

            if "diagram" in question.lower() or "draw" in question.lower():
                if st.session_state.image_pipe:
                    image = generate_diagram(st.session_state.image_pipe, question)
                    st.image(image)
                else:
                    st.info("Load image model from sidebar.")
    else:
        st.warning("Please upload and process a PDF first.")
