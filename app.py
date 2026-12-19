import os
import json
import time
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from google.genai.errors import APIError

app = Flask(__name__)

# Reads GEMINI_API_KEY from environment variables
client = genai.Client()

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def call_gemini_with_fallback(contents, config=None):
    last_error = None
    for model_id in MODELS_TO_TRY:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
            except APIError as e:
                last_error = e
                if e.code in (503, 429):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
            except Exception as e:
                last_error = e
                raise
    raise last_error


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Please enter some text to analyze."}), 400

    try:
        prompt = "\n".join([
            "You are a neural NLP sentiment, emotion, and bias analyzer.",
            "Analyze the text below thoroughly and return structured JSON matching the schema.",
            "- sentiment: strictly one of 'Positive', 'Negative', 'Neutral', or 'Mixed'",
            "- confidence: integer from 0 to 100",
            "- polarity_score: float from -1.0 (very negative) to 1.0 (very positive)",
            "- emotions: list of 2 to 4 detected emotions (e.g., Joy, Anger, Frustration, Urgency, Satisfaction, Sarcasm)",
            "- key_phrases: list of 2 to 5 exact short phrases from the input that drive the sentiment",
            "- bias_flag: boolean (true if the text shows strong bias, hostility, or loaded language)",
            "- neutral_rewrite: a calm, objective, neutral version of the input text",
            "- explanation: 1 to 2 clear sentences explaining the classification",
            "",
            "INPUT TEXT:",
            text,
        ])

        response_schema = {
            "type": "OBJECT",
            "properties": {
                "sentiment": {"type": "STRING"},
                "confidence": {"type": "INTEGER"},
                "polarity_score": {"type": "NUMBER"},
                "emotions": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
                "key_phrases": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
                "bias_flag": {"type": "BOOLEAN"},
                "neutral_rewrite": {"type": "STRING"},
                "explanation": {"type": "STRING"},
            },
            "required": [
                "sentiment",
                "confidence",
                "polarity_score",
                "emotions",
                "key_phrases",
                "bias_flag",
                "neutral_rewrite",
                "explanation",
            ],
        }

        res = call_gemini_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        result_data = json.loads(res.text)
        return jsonify(result_data)

    except Exception as e:
        return jsonify({"error": f"Backend error: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
