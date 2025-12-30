# Qwen3:4b Hibrit RAG Asistanı

Bu proje, yerel olarak çalışan Qwen3:4b dil modelini gelişmiş arama teknikleriyle birleştirerek PDF dokümanlarınız üzerinden soru-cevap yapmanızı sağlayan bir sistemdir.

Standart RAG uygulamalarının aksine, bu proje sadece vektör benzerliğine bakmaz; hem anlam hem de anahtar kelime eşleşmesini bir arada kullanarak çok daha doğru sonuçlar üretir.

## Projenin Amacı

Büyük dil modellerine (LLM) kendi dokümanlarınızı tanıtırken en büyük sorun, doğru bilginin bulunup modele verilememesidir. Bu proje, "Hibrit Arama" ve "Yeniden Sıralama" (Re-ranking) yöntemlerini kullanarak bu sorunu çözer.

## Nasıl Çalışır? (Teknik Altyapı)

Sistem şu 4 aşamalı mantıkla çalışır:

1.  **Akıllı Bölümleme (Chunking):** PDF dosyaları `tiktoken` kütüphanesi kullanılarak kelime bütünlüğü bozulmadan parçalara ayrılır.
2.  **Hibrit Arama (Hybrid Search):** Kullanıcının sorusu iki farklı yöntemle aranır:
    * **Vektör Araması (ChromaDB):** Anlamsal benzerlikleri bulur.
    * **BM25 Araması:** Kelime bazlı tam eşleşmeleri bulur.
3.  **Birleştirme (RRF):** Bu iki aramadan gelen sonuçlar "Reciprocal Rank Fusion" algoritması ile harmanlanır.
4.  **Yeniden Sıralama (Re-ranking):** En iyi adaylar, Cross-Encoder modeli ile tekrar puanlanır ve en alakalı içerik Qwen modeline gönderilir.

## Kurulum

Gerekli kütüphaneleri yüklemek için aşağıdaki komutu kullanabilirsiniz:

```bash
pip install pymupdf tiktoken sentence-transformers rank-bm25 chromadb numpy streamlit ollama pandas 
```

# How to run
```python
streamlit run app.py
```