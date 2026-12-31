# SOF User Behavior and Revenue Analysis

This project analyzes session-level data from a sports organization to uncover insights on user activity, revenue contribution, and session preferences. It uses data science techniques including segmentation, RFM analysis, and clustering.

The raw session workbook is **not published** in this repository. It contains member-identifying fields and is withheld from the public tree. The notebooks document the analysis steps and expect a local private copy of the source file when you run them.

## 📂 Project Structure

| Notebook | Description |
|----------|-------------|
| `01_data_preparation.ipynb` | Load and preprocess a local private session workbook |
| `02_user_segmentation.ipynb` | Categorize users as Heavy, Medium, or Light |
| `03_revenue_analysis.ipynb` | Calculate and compare revenue by user group |
| `04_visualization.ipynb` | Generate plots for session types, revenue distribution, and activity |
| `05_rfm_modeling.ipynb` | RFM-based segmentation and classification modeling |
| `06_clustering_analysis.ipynb` | Explore alternative user clustering using unsupervised learning |

## ✅ Getting Started

1. Place a private local copy of the session workbook in this directory. The file is not available as a public download from this repository.
2. Open `01_data_preparation.ipynb` and run the cells to load and inspect the local data.
3. Continue with the other notebooks in sequence.

## 🧰 Dependencies
- Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, openpyxl)
- Jupyter Notebook

---

© 2025 SOF Analytics Project
