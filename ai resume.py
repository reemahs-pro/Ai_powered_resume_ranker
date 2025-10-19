import streamlit as st
import PyPDF2
from sentence_transformers import SentenceTransformer, util
import torch

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

st.set_page_config(page_title="AI Resume Ranker", page_icon="🧠", layout="centered")

st.markdown("""
    <h2 style='text-align:center; color:#2E86C1;'>🧠 AI-Powered Resume Ranker</h2>
    <p style='text-align:center;'>Upload multiple resumes and compare them with your Job Description (JD)</p>
    <hr>
""", unsafe_allow_html=True)

jd_text = st.text_area("📋 Enter Job Description", placeholder="Paste your job description here...")
uploaded_files = st.file_uploader("📂 Upload Resume PDFs", type="pdf", accept_multiple_files=True)

if st.button("🚀 Rank Resumes"):
    if jd_text and uploaded_files:
        with st.spinner("Analyzing resumes... Please wait."):
            jd_embedding = model.encode(jd_text, convert_to_tensor=True)
            results = []

            for file in uploaded_files:
                try:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = "".join([page.extract_text() for page in pdf_reader.pages])
                    if not text.strip():
                        st.warning(f"{file.name}: No readable text found.")
                        continue
                    resume_embedding = model.encode(text, convert_to_tensor=True)
                    similarity = util.cos_sim(jd_embedding, resume_embedding).item()
                    results.append((file.name, similarity))
                except Exception as e:
                    st.error(f"Error processing {file.name}: {e}")

            if results:
                sorted_results = sorted(results, key=lambda x: x[1], reverse=True)

                st.success("✅ Ranking complete!")
                st.subheader("🏆 Resume Rankings (Higher = Better Match):")

                for rank, (name, score) in enumerate(sorted_results, start=1):
                    st.markdown(f"**{rank}. {name}** — ATS Score: {round(score*100, 2)}%")
            else:
                st.error("No valid resumes processed.")
    else:
        st.warning("⚠️ Please upload resumes and enter a job description first.")

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:gray;'>© 2025 AI Resume Ranker | Developed with ❤️ in Streamlit</p>",
    unsafe_allow_html=True
)
