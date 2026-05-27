from transformers import pipeline
import gradio as gr

# Available models
models = {
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "German": "Helsinki-NLP/opus-mt-en-de",
    "Spanish": "Helsinki-NLP/opus-mt-en-es",
    "Hindi": "Helsinki-NLP/opus-mt-en-hi"
}

def translate_text(text, language):

    translator = pipeline(
        task=f"translation_en_to_{language[:2].lower()}",
        model=models[language]
    )

    translated = translator(text)

    return translated[0]["translation_text"]

demo = gr.Interface(
    fn=translate_text,

    inputs=[
        gr.Textbox(
            lines=5,
            placeholder="Enter English text here..."
        ),

        gr.Dropdown(
            choices=["French", "German", "Spanish", "Hindi"],
            value="French",
            label="Select Language"
        )
    ],

    outputs=gr.Textbox(label="Translated Text"),

    title="🌍 AI Language Translator",

    description="Translate English text into multiple languages using Hugging Face Transformers",

    theme=gr.themes.Soft()
)

demo.launch(share=True)