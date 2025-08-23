# app.py
import gradio as gr
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import ast

def load_artifacts():
    """
    Loads all the pre-trained model artifacts from the 'models' directory.
    This function is designed to be robust for a server environment.
    """
    # The relative path './models' is essential for Hugging Face
    MODELS_DIR = './models'

    # Check if the models directory exists
    if not os.path.isdir(MODELS_DIR):
        raise FileNotFoundError(
            "The 'models' directory was not found. "
            "Please ensure your saved model files are in a 'models' folder "
            "in your repository."
        )

    # Load Content-Based model components
    cosine_sim = joblib.load(os.path.join(MODELS_DIR, 'cosine_sim.pkl'))
    indices = joblib.load(os.path.join(MODELS_DIR, 'indices.pkl'))
    cb_df = pd.read_csv(os.path.join(MODELS_DIR, 'cb_df.csv'))

    # Load k-NN model components
    knn_model = joblib.load(os.path.join(MODELS_DIR, 'knn_model.pkl'))
    movie_to_idx = joblib.load(os.path.join(MODELS_DIR, 'knn_movie_to_idx.pkl'))
    item_user_sparse_matrix = joblib.load(os.path.join(MODELS_DIR, 'knn_item_user_matrix.pkl'))

    # Create the reverse mapper for k-NN
    idx_to_movie = {i: movie for movie, i in movie_to_idx.items()}

    return {
        "cosine_sim": cosine_sim,
        "indices": indices,
        "cb_df": cb_df,
        "knn_model": knn_model,
        "movie_to_idx": movie_to_idx,
        "item_user_sparse_matrix": item_user_sparse_matrix,
        "idx_to_movie": idx_to_movie
    }

# --- Load artifacts globally on app startup ---
print("Loading model artifacts...")
try:
    artifacts = load_artifacts()
    print("✅ All model artifacts loaded successfully.")
except FileNotFoundError as e:
    print(f"❌ CRITICAL ERROR: {e}")
    # If artifacts can't be loaded, the app can't run.
    # We'll create a placeholder app to show the error.
    artifacts = None

# --- Core Recommendation Logic ---
def get_knn_recommendations(movie_title):
    """Generates recommendations using the k-NN model."""
    if movie_title not in artifacts["movie_to_idx"]:
        return []
    idx = artifacts["movie_to_idx"][movie_title]
    distances, indices_knn = artifacts["knn_model"].kneighbors(artifacts["item_user_sparse_matrix"][idx], n_neighbors=11)
    neighbor_indices = indices_knn.squeeze()[1:]
    return [artifacts["idx_to_movie"][i] for i in neighbor_indices]

def get_content_based_recs_with_scores(title, n=50):
    """Generates recommendations using the Content-Based model."""
    if title not in artifacts["indices"]: return pd.DataFrame()
    idx = artifacts["indices"][title]
    sim_scores = sorted(list(enumerate(artifacts["cosine_sim"][idx])), key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    recs_df = artifacts["cb_df"].iloc[movie_indices].copy()
    recs_df['cb_score'] = [s[1] for s in sim_scores]
    return recs_df

def get_hybrid_recommendations(movie_title, alpha):
    """Combines CB and k-NN recommendations into a hybrid list."""
    try:
        cb_recs = get_content_based_recs_with_scores(movie_title)
        if cb_recs.empty:
            return pd.DataFrame(), f"Movie '{movie_title}' not found in our content-based dataset."

        knn_recs = get_knn_recommendations(movie_title)

        # Create a score for k-NN recommendations based on rank
        knn_scores = {title: 1.0 - (i * 0.1) for i, title in enumerate(knn_recs)}

        # Apply the k-NN score boost to the content-based candidates
        cb_recs['cf_score'] = cb_recs['title'].map(knn_scores).fillna(0)
        cb_recs['hybrid_score'] = (1 - alpha) * cb_recs['cb_score'] + alpha * cb_recs['cf_score']

        recs = cb_recs.sort_values('hybrid_score', ascending=False)

        # Format the output
        output_df = recs[['title', 'genres']].head(10).copy()
        # Safely evaluate the 'genres' string, which might be read as a literal string from the CSV
        output_df['genres'] = output_df['genres'].apply(lambda x: ', '.join(ast.literal_eval(x)) if isinstance(x, str) and x.startswith('[') else x)

        explanation = (f"Because you liked '{movie_title}', these recommendations are a hybrid of:\n"
                       f"1. Content Similarity (shared genres, keywords, etc.)\n"
                       f"2. Item-to-Item Similarity (other movies rated similarly by users)")

        return output_df, explanation
    except Exception as e:
        return pd.DataFrame(), f"An unexpected error occurred: {e}"

# --- Build the Gradio UI ---
def create_demo():
    """Creates and returns the Gradio interface."""
    if artifacts is None:
        # If models failed to load, show an error message in the UI
        with gr.Blocks(theme=gr.themes.Soft()) as demo:
            gr.Markdown("# ❌ Error")
            gr.Markdown("Could not load the recommendation models. Please check the logs for more details.")
        return demo

    movie_titles_list = artifacts["indices"].index.tolist()
    cleaned_movie_titles = sorted([str(title) for title in movie_titles_list if pd.notna(title)])

    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎬 Movie Recommendation System")
        gr.Markdown("An interactive demo of a hybrid recommendation system combining content-based and collaborative filtering.")

        with gr.Row():
            with gr.Column(scale=1):
                movie_title_input = gr.Dropdown(label="Select a Movie You Like", choices=cleaned_movie_titles)
                alpha_slider = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.1, label="Hybrid Weight (more weight to item similarity)")
                btn = gr.Button("Get Recommendations")

            with gr.Column(scale=2):
                output_df = gr.DataFrame(headers=['Title', 'Genres'], label="Top 10 Recommendations")
                output_explanation = gr.Textbox(label="Explanation", lines=4)

        btn.click(fn=get_hybrid_recommendations,
                  inputs=[movie_title_input, alpha_slider],
                  outputs=[output_df, output_explanation])
    return demo

# --- Launch the App ---
if __name__ == "__main__":
    app = create_demo()
    print("\n🚀 Launching Gradio app...")
    app.launch()