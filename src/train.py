# src/train.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

def train_models():
    """
    Loads the preprocessed data, trains the Content-Based and k-NN models,
    and saves the final model artifacts.
    """
    print("--- Starting Model Training ---")

    # Define file paths
    MODELS_DIR = './models'
    
    # Load preprocessed data
    print("Loading preprocessed data...")
    df = pd.read_csv(os.path.join(MODELS_DIR, 'movies_processed.csv'))
    ratings_df = pd.read_csv(os.path.join(MODELS_DIR, 'ratings_processed.csv'))

    # --- 1. Content-Based Model Training ---
    print("Training Content-Based model...")
    cb_df = df.sample(10000, random_state=42).copy().reset_index(drop=True)
    cb_df['overview'] = cb_df['overview'].fillna('')
    
    def create_soup(x):
        # Convert lists back from string representation if necessary
        keywords = ast.literal_eval(x['keywords']) if isinstance(x['keywords'], str) else x['keywords']
        genres = ast.literal_eval(x['genres']) if isinstance(x['genres'], str) else x['genres']
        return (x['overview'] + ' ' + ' '.join(keywords) + ' ' + ' '.join(genres) + ' ' + str(x['director']))
    
    cb_df['soup'] = cb_df.apply(create_soup, axis=1)

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(cb_df['soup'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(cb_df.index, index=cb_df['title']).drop_duplicates()

    # --- 2. k-NN Collaborative Filtering Model Training ---
    print("Training k-NN Collaborative Filtering model...")
    movie_ratings_df = ratings_df.merge(df[['movieId', 'title']], on='movieId')
    
    # Filter for active users and popular movies
    user_rating_counts = movie_ratings_df['userId'].value_counts()
    active_users = user_rating_counts[user_rating_counts >= 15].index
    filtered_ratings = movie_ratings_df[movie_ratings_df['userId'].isin(active_users)]

    movie_rating_counts = filtered_ratings['title'].value_counts()
    popular_movies = movie_rating_counts[movie_rating_counts >= 15].index
    filtered_ratings = filtered_ratings[filtered_ratings['title'].isin(popular_movies)]

    item_user_matrix = filtered_ratings.pivot_table(index='title', columns='userId', values='rating').fillna(0)
    item_user_sparse_matrix = csr_matrix(item_user_matrix.values)

    knn_model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=11)
    knn_model.fit(item_user_sparse_matrix)
    movie_to_idx = {movie: i for i, movie in enumerate(item_user_matrix.index)}

    # --- 3. Save All Model Artifacts ---
    print("Saving all model artifacts to the 'models' directory...")
    # Content-Based artifacts
    joblib.dump(cosine_sim, os.path.join(MODELS_DIR, 'cosine_sim.pkl'))
    joblib.dump(indices, os.path.join(MODELS_DIR, 'indices.pkl'))
    joblib.dump(tfidf_matrix, os.path.join(MODELS_DIR, 'tfidf_matrix.pkl'))
    cb_df.to_csv(os.path.join(MODELS_DIR, 'cb_df.csv'), index=False)
    
    # k-NN artifacts
    joblib.dump(knn_model, os.path.join(MODELS_DIR, 'knn_model.pkl'))
    joblib.dump(movie_to_idx, os.path.join(MODELS_DIR, 'knn_movie_to_idx.pkl'))
    joblib.dump(item_user_sparse_matrix, os.path.join(MODELS_DIR, 'knn_item_user_matrix.pkl'))

    print("✅ Model training complete.")

if __name__ == '__main__':
    train_models()