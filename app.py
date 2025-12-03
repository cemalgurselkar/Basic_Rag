import streamlit as st
import tempfile, os, ollama
import pandas as pd
from rag import PDFProcessor, VectorDB, HybridRetriever

OLLAMA_MODEL = "qwen3:4b" 
TOP_K = 4

st.set_page_config(page_title="PDF RAG Asistanı", layout="wide")

st.markdown("""
    <style>
    .stTextArea textarea {font-size: 14px !important;}
    .stDataFrame {width: 100% !important;}
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Veri Hazırlama")
    uploaded = st.file_uploader("PDF'leri seçin", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Sistemi Başlat") and uploaded:
        processor = PDFProcessor()
        all_chunks = []
        
        status = st.empty()
        bar = st.progress(0)
        
        for i, f in enumerate(uploaded):
            status.text(f"İşleniyor: {f.name}...")
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            
            try:
                file_chunks = processor.load_pdf(tmp_path)

                for chunk in file_chunks:
                    chunk["pdf_name"] = f.name  
                
                all_chunks.extend(file_chunks)
            except Exception as e:
                st.error(f"Hata ({f.name}): {e}")
            finally:
                os.remove(tmp_path)
            
            bar.progress((i + 1) / len(uploaded))
            
        status.empty()
        bar.empty()

        vdb = VectorDB()
        vdb.add_documents(all_chunks)

        st.session_state["vdb"] = vdb
        st.session_state["retriever"] = HybridRetriever(vdb)
        st.session_state["all_chunks"] = all_chunks 
        
        st.success(f"Hazır! İndeksleme tamamlandı.")

if "all_chunks" in st.session_state and st.session_state["all_chunks"]:
    with st.expander("Veri Seti ve Chunk Analizi", expanded=False):
        chunks = st.session_state["all_chunks"]
        df = pd.DataFrame(chunks)
        
        # İstatistik Göstergeleri (Metrics)
        col1, col2, col3 = st.columns(3)
        col1.metric("Toplam PDF", len(df['pdf_name'].unique()))
        col2.metric("Toplam Chunk (Parça)", len(df))
        col3.metric("Ortalama Token/Chunk", f"{int(df['token_count'].mean())}")
        
        st.markdown("---")
        st.markdown("**Chunk Verileri:**")
        
        # Tabloyu geniş göstermek için use_container_width=True
        st.dataframe(
            df[['pdf_name', 'page_number', 'token_count', 'text']], 
            use_container_width=True, 
            height=300
        )

# 2. BÖLÜM: CHAT ARAYÜZÜ
if "retriever" in st.session_state:
    st.divider()
    
    if q := st.text_input("Sorunuzu buraya yazın:"):
        
        with st.spinner("Kaynaklar taranıyor..."):
            hits = st.session_state["retriever"].retriever(q, top_k=TOP_K)
            contexts = [h["text"] for h in hits]

        with st.spinner("Cevap yazılıyor..."):
            prompt = (
                "You are a helpful assistant. Answer the question using ONLY the provided context. "
                "If the context is insufficient, say 'Verilen dökümanlarda bu bilgi yok'.\n\n"
                f"Context:\n{' '.join(contexts)}\n\nQuestion: {q}\nAnswer:"
            )
            response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
            answer = response["response"].strip()

        st.markdown("### Cevap")
        st.write(answer)

        st.markdown("### Kaynak")

        if hits:
            tab_titles = [f"Kaynak #{i+1}" for i in range(len(hits))]
            tabs = st.tabs(tab_titles)
            
            for i, tab in enumerate(tabs):
                hit = hits[i]
                with tab:
                    col_meta, col_score = st.columns([3, 1])
                    with col_meta:
                        st.caption(f"**Dosya:** {hit['metadata']['pdf_name']} | **Sayfa:** {hit['metadata']['page_number']}")
                    with col_score:
                        score = hit['rerank_score']
                        color = "green" if score > 0 else "red"
                        st.markdown(f"<span style='color:{color}; font-weight:bold'>Güven Skoru: {score:.4f}</span>", unsafe_allow_html=True)
                    
                    st.info(hit['text'])
        else:
            st.warning("Bu soruyla eşleşen bir kaynak bulunamadı.")

else:
    st.info("Başlamak için lütfen sol menüden PDF yükleyin ve 'Sistemi Başlat' butonuna basın.")