import gradio as gr
import pandas as pd
import pickle

# Load the trained model
with open("insurance_model.pkl", "rb") as file:
    model = pickle.load(file)


def predict_insurance_cost(age, sex, bmi, children, smoker, region):
    # Create input DataFrame
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region": [region]
    })

    # Feature engineering (same as training)
    input_data["age_bmi_interaction"] = input_data["age"] * input_data["bmi"]

    # Prediction
    prediction = model.predict(input_data)[0]

    return f"Predicted Medical Insurance Cost: ${prediction:.2f}"


# Gradio Interface
interface = gr.Interface(
    fn=predict_insurance_cost,
    inputs=[
        gr.Slider(18, 100, step=1, label="Age"),
        gr.Dropdown(["male", "female"], label="Sex"),
        gr.Slider(10, 50, step=0.1, label="BMI"),
        gr.Slider(0, 5, step=1, label="Number of Children"),
        gr.Dropdown(["yes", "no"], label="Smoker"),
        gr.Dropdown(
            ["southwest", "southeast", "northwest", "northeast"],
            label="Region"
        )
    ],
    outputs=gr.Textbox(label="Prediction Result"),
    title="Medical Insurance Cost Prediction",
    description="Enter personal details to predict medical insurance charges using a trained machine learning model."
)

# Launch the app
interface.launch(share=True)
