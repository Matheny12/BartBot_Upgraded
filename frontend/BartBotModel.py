from ai_models import AIModel
from typing import List, Dict, Optional, Generator
import requests
import os
import time
import io
import streamlit as st
from PIL import Image as PILImage
from google import genai
from google.genai import types
from bs4 import BeautifulSoup

class BartBotModel(AIModel):
    def __init__(self):
        # The Brain: Local PyTorch API
        self.local_api_url = "http://127.0.0.1:8000/api/generate"
        
        # The Director: Google GenAI (Veo + Vision)
        try:
            self.api_key = st.secrets["GEMINI_KEY"]
        except (KeyError, AttributeError):
            self.api_key = os.getenv("GEMINI_KEY")
            
        self.veo_client = genai.Client(api_key=self.api_key)

    def _web_search(self, query: str) -> List[Dict[str, str]]:
        """Search DuckDuckGo (HTML version) for results."""
        url = f"https://html.duckduckgo.com/html/?q={query}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        try:
            response = requests.get(url, headers=headers, timeout=10)
            if response.status_code != 200:
                return []
            
            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            for link in soup.find_all("a", class_="result__a", limit=3):
                results.append({
                    "title": link.text.strip(),
                    "url": link["href"]
                })
            return results
        except Exception as e:
            print(f"[BartBot] Search error: {e}")
            return []

    def _get_page_content(self, url: str) -> str:
        """Scrape a page and return clean text."""
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            r = requests.get(url, headers=headers, timeout=5)
            soup = BeautifulSoup(r.text, "html.parser")
            for script in soup(["script", "style"]):
                script.decompose()
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            clean_text = '\n'.join(chunk for chunk in chunks if chunk)
            return clean_text[:800] # Stay within small context limits
        except Exception as e:
            print(f"[BartBot] Scrape error for {url}: {e}")
            return ""

    def generate_response(self, messages, system_prompt, file_data=None):
        
        # 1. Grab the user's latest message and build history
        last_user_message = messages[-1]["content"]
        
        # Build a brief conversation context (last 4 messages)
        history_context = ""
        for msg in messages[-5:-1]:
            role = "User" if msg["role"] == "user" else "Assistant"
            content = msg["content"]
            if isinstance(content, str) and not content.startswith(("IMAGE_DATA:", "VIDEO_DATA:")):
                history_context += f"{role}: {content[:100]}\n"

        # 2. Determine if we need to search the web
        unknown_phrases = [
            "i don't know", "i'm not sure", "i am not sure", "unknown", 
            "resting", "not specified", "john worthing", "algernon", "jack"
        ]
        current_info_keywords = ["today", "now", "current", "latest", "weather", "news", "price of", "time in", "forecast", "who is", "what is"]
        is_asking_current = any(k in last_user_message.lower() for k in current_info_keywords)

        # Pre-check: If we have vision data, we might need a different path, but here we focus on text
        web_info = ""
        if is_asking_current:
            yield "*(Scanning the web for you...)*\n\n"
            search_results = self._web_search(last_user_message)
            if search_results:
                first_url = search_results[0]["url"]
                content = self._get_page_content(first_url)
                if content:
                    web_info = f"\nWeb Context (from {first_url}): {content}\n"

        # 3. Setup the final payload for local backend
        # We integrate history and web_info into the prompt
        final_instruction = f"{system_prompt}\n\n{history_context}\n{web_info}Current Instruction: {last_user_message}"
        
        payload = {
            "prompt": f"Instruction: {final_instruction}\nResponse: ",
            "max_tokens": 150
        }

        # 4. Send the request to your FastAPI backend
        local_response = ""
        try:
            response = requests.post("http://localhost:8000/api/generate", json=payload, timeout=20)
            response.raise_for_status()
            data = response.json()
            local_response = data.get("response", "").strip()
        except Exception as e:
            print(f"[BartBot] Local brain error: {e}")
            local_response = f"I'm sorry, my local brain encountered an error: {e}"

        if local_response:
            yield local_response
        else:
            yield "I'm sorry, I'm having trouble finding an answer right now."

    def generate_image(self, prompt: str) -> bytes:
        """Painting via Hugging Face FLUX.1-schnell"""
        from huggingface_hub import InferenceClient
        
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise Exception("HF_TOKEN missing in your environment or secrets for image generation.")
        
        print(f"[BartBot] Painting image via FLUX: '{prompt}'")
        client = InferenceClient(api_key=hf_token)
        image = client.text_to_image(prompt, model="black-forest-labs/FLUX.1-schnell")
        
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        return img_byte_arr.getvalue()
    
    def generate_video(self, prompt: str, image_data: bytes = None) -> bytes:
        """Directing via Google Veo 3.1"""
        try:
            model_name = "veo-3.1-fast-generate-preview" 
            config = types.GenerateVideosConfig(
                aspect_ratio="16:9",
                person_generation="allow_adult" 
            )
            
            # The prompt MUST be a string for Veo generate_videos
            # We use GenerateVideosSource to handle both text and image
            if image_data:
                video_source = types.GenerateVideosSource(
                    prompt=prompt,
                    image=types.Image(image_bytes=image_data, mime_type="image/png")
                )
            else:
                video_source = types.GenerateVideosSource(
                    prompt=prompt
                )

            operation = self.veo_client.models.generate_videos(
                model=model_name,
                source=video_source, 
                config=config
            )
            
            while not operation.done:
                time.sleep(5)
                operation = self.veo_client.operations.get(operation)
            
            if operation.error:
                raise Exception(f"Veo Operation failed (Name: {operation.name}): {operation.error}")

            # The SDK might use .result or .response
            res = operation.result or operation.response
            
            if not res or not res.generated_videos:
                # Check for safety filters (RAI)
                filter_msg = ""
                if res:
                    if getattr(res, 'rai_media_filtered_count', 0):
                        reasons = getattr(res, 'rai_media_filtered_reasons', [])
                        filter_msg = f" (Content filtered: {res.rai_media_filtered_count} videos. Reasons: {reasons})"
                
                metadata = getattr(operation, 'metadata', 'No metadata')
                raise Exception(f"Veo Operation finished but no videos were generated{filter_msg}. Name: {operation.name}, Metadata: {metadata}")
                
            return res.generated_videos[0].video.video_bytes
                
        except Exception as e:
            raise Exception(f"Veo Video generation failed: {e}")
