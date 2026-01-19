import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import tkinter as tk
from tkinter import messagebox, ttk

# -------------------------------
# 1. Load & Preprocess Data
# -------------------------------
data = pd.read_csv("train.csv")

if "index" in data.columns:
    data = data.drop("index", axis=1)

data = data.ffill()

label_encoders = {}
for col in data.select_dtypes(include=["object"]).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

X = data.drop("Depression", axis=1)
y = data["Depression"]

# -------------------------------
# 2. Train Model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))

# -------------------------------
# 3. Tkinter GUI
# -------------------------------
root = tk.Tk()
root.title("🧠 Depression Predictor")
root.geometry("620x720")
root.configure(bg="#f0f4f7")

# Title
tk.Label(
    root,
    text="Depression Prediction App",
    font=("Arial", 20, "bold"),
    bg="#1f3c88",
    fg="white",
    pady=10
).pack(fill="x")

# Form frame
form_frame = tk.Frame(root, bg="#f0f4f7", padx=20, pady=10)
form_frame.pack(fill="x")

widgets = []

for i, col in enumerate(X.columns):
    tk.Label(
        form_frame,
        text=col,
        font=("Arial", 12),
        bg="#f0f4f7"
    ).grid(row=i, column=0, sticky="w", pady=4)

    # Categorical → dropdown
    if col in label_encoders:
        widget = ttk.Combobox(
            form_frame,
            values=list(label_encoders[col].classes_),
            state="readonly",
            width=22
        )

    # Age → typing ONLY
    elif "Age" in col:
        widget = tk.Entry(
            form_frame,
            width=24
        )

    # Other numeric → 0 to 10 (typing allowed)
    else:
        widget = ttk.Combobox(
            form_frame,
            values=[str(i) for i in range(0, 11)],
            state="readonly",
            width=22
        )

    widget.grid(row=i, column=1, padx=10, pady=4)
    widgets.append(widget)

# Result label
result_label = tk.Label(
    root,
    text="Your result will appear here",
    font=("Arial", 14, "bold"),
    bg="#f0f4f7"
)
result_label.pack(pady=(8, 12))

# Prediction logic
def predict_depression():
    try:
        values = []
        for col, widget in zip(X.columns, widgets):
            val = widget.get().strip()

            if val == "":
                raise ValueError(f"{col} is required")

            if col in label_encoders:
                val = label_encoders[col].transform([val])[0]
            else:
                val = float(val)

            values.append(val)

        person = pd.DataFrame([values], columns=X.columns)
        pred = model.predict(person)[0]

        if pred == 1:
            result_label.config(text="🔴 Person is likely Depressed", fg="red")
        else:
            result_label.config(text="🟢 Person is Not Depressed", fg="green")

    except ValueError:
        messagebox.showerror("Input Error", "Numeric fields must contain numbers only")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# Predict button
tk.Button(
    root,
    text="Predict",
    command=predict_depression,
    bg="#1f3c88",
    fg="white",
    font=("Arial", 12, "bold"),
    padx=20,
    pady=8
).pack(pady=6)

# Status bar
tk.Label(
    root,
    text=f"Model Accuracy: {accuracy:.2f}",
    bd=1,
    relief="sunken",
    anchor="w",
    bg="lightgray"
).pack(side="bottom", fill="x")

root.mainloop()
