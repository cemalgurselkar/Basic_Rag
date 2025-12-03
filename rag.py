import fitz
import tiktoken
import os
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import chromadb
import numpy as np

CHUNK_SIZE = 800
OVERLAP = 150
TOP_K_RETRIEVAL = 10
TOP_K_RERANK = 5


class PDFProcessor:
    def __init__(self, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def load_pdf(self, pdf_path):
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        pdf_name = os.path.basename(pdf_path).replace('.pdf', '')

        doc = fitz.open(pdf_path)
        chunks = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")

            page_chunks = self._chunk_text(text, page_num + 1, pdf_name)
            chunks.extend(page_chunks)
        doc.close()
        return chunks

    def _chunk_text(self, text, page_num, pdf_name):
        
        tokens = self.encoding.encode(text)
        chunks = []

        start = 0
        chunk_id = 0

        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            chunks.append({
                "text": chunk_text,
                "page_number":page_num,
                "chunk_id": f"{pdf_name}_p{page_num}_c{chunk_id}",
                "token_count": len(chunk_tokens),
                "pdf_name": pdf_name
            })

            chunk_id += 1
            start += self.chunk_size - self.overlap
        
        return chunks

class VectorDB:
    def __init__(self, persist_dict = "./chromaDB"):
        self.persist_dict = persist_dict
        os.makedirs(persist_dict, exist_ok=True)

        self.embed_model = SentenceTransformer("all-mpnet-base-v2")
        self.client = chromadb.PersistentClient(path=persist_dict)

        try:
            self.collection = self.client.get_collection(
                name= "pdfs"
            )
        except:
            self.collection = self.client.create_collection(
                name="pdfs",
                metadata={"hnsw:space": "cosine"}
            )

    def add_documents(self, chunks):
              
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [{
            "page_number": chunk["page_number"],
            "chunk_id": chunk["chunk_id"],
            "token_count": chunk["token_count"],
            "pdf_name": chunk["pdf_name"]
        } for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]

        batch_size = 32
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            batch_id = ids[i:i+batch_size]

            embeddings = self.embed_model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=False
            ).tolist()

            self.collection.add(
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_metadatas,
                ids=batch_id
            )

    def search(self, query, top_k=TOP_K_RETRIEVAL):
        query_embed = self.embed_model.encode(
            query,
            convert_to_numpy=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embed],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        chunks = []
        for i in range(len(results["ids"][0])):
            chunks.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            })
        
        return chunks

    def get_all_documents(self):
        results = self.collection.get(include=["documents", "metadatas"])
        return {"documents": results["documents"], "metadatas": results["metadatas"]}

class HybridRetriever:
    def __init__(self, vectorDB: VectorDB):
        self.vectorDB = vectorDB
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        self.bm25 = None
        self.all_docs_data = []
        self.semantic_weight = 0.85
        self.bm25_weight = 0.15

    def init_bm25(self):
        if self.bm25 is not None:
            return
        
        db_data = self.vectorDB.get_all_documents()
        documents = db_data["documents"]
        metadatas = db_data["metadatas"]

        self.all_docs_data = [{"text": t, "metadata": m} for t, m in zip(documents, metadatas)]
        
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def retriever(self, query, top_k=TOP_K_RERANK, top_k_retrieval=TOP_K_RETRIEVAL):

        semantic_result = self.vectorDB.search(query, top_k_retrieval)

        self.init_bm25()
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        top_bm25_indices = np.argsort(bm25_scores)[::-1][:top_k_retrieval]
        
        bm25_results = []
        for idx in top_bm25_indices:

            doc_data = self.all_docs_data[idx]
            bm25_results.append({
                "text": doc_data["text"],
                "metadata": doc_data["metadata"],
                "score": bm25_scores[idx]
            })

        fused_results = self._reciprocal_rank_fusion(semantic_result, bm25_results)

        reranked_result = self._rerank(query, fused_results, top_k)
        return reranked_result

    def _reciprocal_rank_fusion(self, semantic_result, bm25_result):
        k = 60
        scores = {}
        doc_map = {} 

        for rank, result in enumerate(semantic_result):
            text = result["text"]

            score = self.semantic_weight / (k + rank + 1)
            scores[text] = scores.get(text, 0) + score
            doc_map[text] = result 

        for rank, result in enumerate(bm25_result):
            text = result["text"]
            score = self.bm25_weight / (k + rank + 1)
            scores[text] = scores.get(text, 0) + score
            if text not in doc_map:
                doc_map[text] = result 
        
        sorted_texts = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        fused_result = []
        for text in sorted_texts[:TOP_K_RETRIEVAL]:
            result = doc_map[text].copy()
            result["fusion_score"] = scores[text]
            fused_result.append(result)
        
        return fused_result

    def _rerank(self, query, results, top_k):
        if not results:
            return []
        
        pairs = [[query, result["text"]] for result in results]
        rerank_scores = self.reranker.predict(pairs)

        for i, result in enumerate(results):
            result["rerank_score"] = float(rerank_scores[i])

        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]