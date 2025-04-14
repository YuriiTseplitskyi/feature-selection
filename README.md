# Workshop Project

This repository contains materials for feature selection workshop. The contents include Jupyter notebooks, data files, and supporting documents.

## Project Structure


- **`main.ipynb`**  
  The primary notebook that demonstrates various techniques including data visualization, feature selection, and model evaluation.

- **`homework/`**  
  Contains homework notebooks (`hw1.ipynb` and `hw2.ipynb`) with exercises.

- **`data/`**  
  - **`rain/`**: Contains the raw rain dataset (`rain.csv`) for weather predictions.
  - **`wine/`**: Contains training and testing splits with noise for the wine dataset (`X_train.csv`, `X_test.csv`).

- **`requirements.txt`**  
  Lists dependencies required to run the notebooks.

- **`workshop.pptx`**  
  Presentation with workshop slides.

## Setup

1. **Clone the Repository**

   ```sh
   git clone <repository_url>
   cd workshop
   ```

2. **Create and Activate a Virtual Environment**

   ```sh
   # On Windows
   python -m venv .venv
   .venv\Scripts\activate

   # On macOS/Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**

   ```sh
   pip install -r requirements.txt
   ```

## Homework Instructions

- **`hw1.ipynb`**: Write custom implementation of K-best and RFE feature selection methods. They are present in `KBest` and `RFE` sections of the jupyter notebook. In the end run code in `Results` section to see the results of all the feature selection methods.

- **`hw2.ipynb`**: Perform feature selection. The dataset is preprocessed, splitted into train and test sets.