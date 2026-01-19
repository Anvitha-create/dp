\# Depression Prediction System



A machine learning–based desktop application that analyzes behavioral and demographic indicators

to identify \*\*high-risk depression patterns\*\*.  

The project combines a trained ML model with a Tkinter-based GUI for interactive prediction.



> ⚠️ Disclaimer: This project is strictly for educational purposes and \*\*does not provide medical diagnosis\*\*.



---



\## Tech Stack

\- Python 3

\- Pandas

\- NumPy

\- Scikit-learn

\- Tkinter (GUI)



---



\## Features

\- Data preprocessing with missing-value handling

\- Automatic encoding of categorical features

\- Random Forest classification model

\- Model performance evaluation (accuracy \& classification report)

\- User-friendly GUI for real-time prediction



---



\## Project Workflow

1\. Load dataset (`train.csv`)

2\. Clean and preprocess data

3\. Encode categorical variables

4\. Split data into training and testing sets

5\. Train Random Forest model

6\. Evaluate model performance

7\. Accept user inputs via GUI

8\. Predict depression risk indicators



---



\## Files Description

| File | Description |

|-----|------------|

| `depression\_prediction.py` | Full pipeline: preprocessing, model training, evaluation, and GUI |

| `train.csv` | Dataset used for training and testing |

| `requirements.txt` | Required Python dependencies |



---



\## How to Run

```bash

pip install -r requirements.txt

python depression\_prediction.py



