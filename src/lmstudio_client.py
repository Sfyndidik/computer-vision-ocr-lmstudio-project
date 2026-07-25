import base64
import mimetypes
from pathlib import Path
from openai import OpenAI

PROMPT = (
    "Read the vehicle license plate in this image. "
    "Return only the characters visible on the main license plate. "
    "Read from left to right. "
    "Do not include the small date text below the plate."
)

def image_to_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime_type or "image/jpeg"

    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"

def clean_prediction(text: str) -> str:
    text = text.strip().upper()

    # Remove common formatting
    text = text.replace("```", "")
    text = text.replace("PLATE:", "")
    text = text.replace("LICENSE PLATE:", "")
    text = text.replace("LICENSEPLATE:", "")

    # Keep only alphanumeric characters
    return "".join(char for char in text if char.isalnum())

class LMStudioOCR:
    def __init__(self, base_url: str, model: str, timeout: int = 120):
        self.client = OpenAI(
            base_url=base_url,
            api_key="lm-studio",
            timeout=timeout,
        )
        self.model = model

    def predict(self, image_path: Path) -> str:
        image_url = image_to_data_url(image_path)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        },
                    ],
                }
            ],
            temperature=0,
            max_tokens=64,
        )

        text = response.choices[0].message.content or ""
        return clean_prediction(text)
