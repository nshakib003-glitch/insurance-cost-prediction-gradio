import pickle
import pandas as pd
import gradio as gr

with open("best_insurance_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_insurance(age, sex, bmi, children, smoker, region):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    prediction = model.predict(input_data)[0]
    return f"Predicted Insurance Charges: ${prediction:.2f}"


app = gr.Interface(
    fn=predict_insurance,
    inputs=[
        gr.Number(label="Age"),
        gr.Dropdown(["male", "female"], label="Sex"),
        gr.Number(label="BMI"),
        gr.Number(label="Number of Children"),
        gr.Dropdown(["yes", "no"], label="Smoker"),
        gr.Dropdown(["northeast", "northwest", "southeast", "southwest"], label="Region")
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Medical Insurance Cost Prediction",
    description="Enter patient information to predict insurance charges."
)

app.launch(share=True)