# **Movie Recommendation System**

This project implements a hybrid movie recommendation system based on the "The Movies Dataset". It combines a **Content-Based Filtering** model with an **Item-Item k-Nearest Neighbors (k-NN) Collaborative Filtering** model to provide personalized movie recommendations. The final application is deployed as an interactive web app using Gradio.

This project fulfills the requirements of the final project for the Machine Learning course.

## **🏛️ Project Structure**

The repository is organized into the following directories:

movie-recommender/  
│  
├── app.py              \# Main script to launch the Gradio web application.  
│  
├── data/               \# (User-provided) Contains the raw .csv datasets.  
│  
├── models/             \# (Generated) Stores trained models and artifacts.  
│  
├── src/  
│   ├── data\_preprocessing.py   \# Script to load, clean, and process the data.  
│   └── train.py                \# Script to train all recommender models.  
│  
├── requirements.txt    \# A list of all necessary Python packages.  
│  
└── README.md           \# This documentation file.

## **🚀 Getting Started**

Follow these instructions to set up and run the project locally.

### **Prerequisites**

* Python 3.9+  
* The project datasets located in the data/ folder.

### **Installation**

1. **Clone the repository:**  
   git clone \<your-repository-url\>  
   cd movie-recommender

2. **Create and activate a virtual environment (recommended):**  
   python3 \-m venv venv  
   source venv/bin/activate  \# On Windows: venv\\Scripts\\activate

3. **Install the required packages:**  
   pip install \-r requirements.txt

## **⚙️ How to Run the Project**

The project must be run in a specific sequence. Execute the following scripts from your terminal in order.

### **Step 1: Preprocess the Data**

This script will load the raw datasets, clean them, and save a final processed DataFrame to be used for training.

python src/data\_preprocessing.py

### **Step 2: Train the Models**

This script will load the preprocessed data, train the Content-Based and k-NN models, and save the final model artifacts to the models/ directory.

python src/train.py

### **Step 3: Launch the Web App**

This script will load the trained models and launch the interactive Gradio application.

python app.py

You can then access the recommender system in your web browser at the local URL provided (usually http://127.0.0.1:7860).

## **🌐 Live Demo**

An interactive version of this application is deployed on Hugging Face Spaces.

**\[Link to your live Hugging Face Space here\]**