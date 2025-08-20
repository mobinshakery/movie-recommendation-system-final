# src/data_preprocessing.py
import os
import pandas as pd
import ast

def preprocess_data():
    """
    Loads raw movie data, cleans it, merges the different files,
    and saves the final processed dataframes for training.
    """
    print("--- Starting Data Preprocessing ---")

    # Define file paths
    # Assumes the script is run from the root of the project directory
    DATA_DIR = './data'
    MODELS_DIR = './models'
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Load raw datasets
    print("Loading raw datasets...")
    movies_df = pd.read_csv(os.path.join(DATA_DIR, 'movies_metadata.csv'), low_memory=False)
    credits_df = pd.read_csv(os.path.join(DATA_DIR, 'credits.csv'))
    keywords_df = pd.read_csv(os.path.join(DATA_DIR, 'keywords.csv'))
    ratings_df = pd.read_csv(os.path.join(DATA_DIR, 'ratings.csv'))

    # --- Data Cleaning and Merging ---
    print("Cleaning and merging data...")
    movies_df = movies_df[movies_df['id'].str.isnumeric()]
    movies_df['id'] = movies_df['id'].astype(int)
    df = movies_df.merge(credits_df, on='id').merge(keywords_df, on='id')

    # Helper functions to parse JSON-like columns
    def parse_and_extract_names(text_repr):
        if not isinstance(text_repr, str): return []
        try:
            items = ast.literal_eval(text_repr)
            return [item['name'] for item in items if 'name' in item] if isinstance(items, list) else []
        except: return []

    def get_director(text_repr):
        if not isinstance(text_repr, str): return ""
        try:
            for item in ast.literal_eval(text_repr):
                if item.get('job') == 'Director': return item.get('name', '')
        except: return ""
        return ""

    df['genres'] = df['genres'].apply(parse_and_extract_names)
    df['keywords'] = df['keywords'].apply(parse_and_extract_names)
    df['director'] = df['crew'].apply(get_director)

    # Finalize the main dataframe
    df = df[['id', 'title', 'overview', 'genres', 'keywords', 'director', 'vote_average', 'vote_count']].copy()
    df.rename(columns={'id': 'movieId'}, inplace=True)

    # --- Save Processed Data ---
    print("Saving processed dataframes to the 'models' directory...")
    df.to_csv(os.path.join(MODELS_DIR, 'movies_processed.csv'), index=False)
    ratings_df.to_csv(os.path.join(MODELS_DIR, 'ratings_processed.csv'), index=False)

    print("✅ Data preprocessing complete.")

if __name__ == '__main__':
    preprocess_data()
