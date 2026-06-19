import numpy as np
import pandas as pd
import os, joblib

class TextEmbedder:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        from sentence_transformers import SentenceTransformer
        print(f'Loading embedding model: {self.model_name}')
        self.model = SentenceTransformer(self.model_name)
        print(f'  Model dimension: {self.model.get_sentence_embedding_dimension()}')
        return self
    
    def embed_descriptions(self, descriptions, batch_size=64, show_progress=True):
        if self.model is None:
            self.load_model()
        texts = [str(t) for t in descriptions]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings
    
    def add_embeddings_to_features(self, df, text_col='description_clean'):
        has_text = df[text_col].str.len() > 0
        print(f'Generating embeddings for {has_text.sum()}/{len(df)} records with text...')
        
        embeddings = np.zeros((len(df), self.model.get_sentence_embedding_dimension()))
        if has_text.any():
            emb = self.embed_descriptions(df.loc[has_text, text_col].tolist())
            embeddings[has_text.values] = emb
        
        emb_df = pd.DataFrame(
            embeddings,
            columns=[f'text_emb_{i}' for i in range(embeddings.shape[1])],
            index=df.index
        )
        return emb_df
    
    def save(self, path='models/text_embedder.pkl'):
        if self.model:
            joblib.dump(self.model, path)
            print(f'Embedder saved to {path}')
    
    def load(self, path='models/text_embedder.pkl'):
        if os.path.exists(path):
            self.model = joblib.load(path)
            print(f'Embedder loaded from {path}')
        return self

if __name__ == '__main__':
    from data_loader import load_data, clean_data
    df = load_data()
    df = clean_data(df)
    
    embedder = TextEmbedder()
    embedder.load_model()
    emb = embedder.add_embeddings_to_features(df)
    print(f'Embedding shape: {emb.shape}')
    embedder.save()
