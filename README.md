# README

## Multimodal Stock Forecasting: Evaluating the Impact of FinBERT Sentiment on LSTM Performance

## 1. Project Overview

This study presents the implementation of a hybrid deep learning
architecture for predicting the next-day closing price of eBay stock.
The approach integrates both structured historical price data and
unstructured sentiment extracted from financial news.

The primary goal is to evaluate whether sentiment features generated
using the **FinBERT** model improve predictive power when combined with
historical pricing data and existing price-driven models.

## 2. Setup and Running the Experiment (Step-by-Step Guide)

The model requires a **GPU runtime** to run the FinBERT sentiment
analysis pipeline.

### 2.1. Prerequisites and Dependencies

No additional installations are required apart from those executed in
the **first cell** of the notebook.\
You must run the following installation command:

    Install transformers torch yfinance Kaggle pandas NumPy scikit-learn tensorflow.

### 2.2. Data Preparation and Execution Flow

Follow the cells in the order provided in the `.ipynb` file:

-   **Cell 1: Install Dependencies**\
    Mandatory step to ensure all required libraries are available.

-   **Cell 2: Load Data**\
    Handles data acquisition, including Kaggle authentication and
    downloading the financial news dataset.\
    You will be prompted to upload your `kaggle.json`; this is essential
    for downloading the data.

-   **Cells 3 & 4: Sentiment Extraction**\
    Runs the `ProsusAI/finbert` model (GPU required).\
    Processes **99,796 news headlines**, extracting and aggregating
    daily sentiment scores (positive, negative, neutral).

-   **Cells 5 & 6: Data Merging**\
    Uses `yfinance` to retrieve EBAY price data (2009--2020).\
    Merges market data with daily sentiment scores and constructs hybrid
    features such as:

    -   sentiment momentum\
    -   sentiment--price interaction terms\
    -   etc.

-   **Cells 7--11: Model Definitions and Training**\
    Defines and trains three competing deep learning models:

    1.  Dual-Pathway Hybrid Model\
    2.  LSTM Baseline\
    3.  DNN Baseline

    Models are trained concurrently for performance comparison.

## 3. Discussion and Insights

### 3.1. Performance Summary

-   The **Hybrid FinBERT-LSTM Model** achieved the **highest accuracy**:
    -   Accuracy: **0.980210**\
    -   MAPE: **0.019790**
-   The **LSTM Baseline (price-only)** had the **lowest raw dollar
    error**:
    -   MAE: **0.8174**
-   The **DNN Baseline** showed **poor performance**:
    -   MAE: **3.9292**\
    -   Accuracy: **0.880830**

### 3.2. Primary Insights

1.  **Metric conflict exists:**

    -   The Hybrid Model achieved the best accuracy.\
    -   The LSTM Baseline minimized the raw MAE.

2.  **Sentiment has low predictive value for next-day returns:**\
    For EBAY (a large-cap stock), public news appears more reactive or
    lagging than predictive.

3.  **Dual-Pathway Architecture was essential:**\
    It filtered out noise from weakly correlated sentiment data while
    maximizing time-series learning capacity, enabling the Hybrid Model
    to achieve the highest accuracy.
