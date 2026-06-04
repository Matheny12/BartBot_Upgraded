from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from model import SimpleLLM
from tokenizers import Tokenizer # <-- The new open-source brain!

# Initialize the API
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. The Tokenizer (Hugging Face BPE)
print("Loading custom BPE tokenizer for the API...")
try:
    tokenizer = Tokenizer.from_file("my_custom_bpe.json")
    vocab_size = tokenizer.get_vocab_size()
except Exception as e:
    print("Error: Could not find tokenizer. Did you run train_bpe.py?")
    vocab_size = 10000

# The library handles all the complex encode/decode math for us now!
encode = lambda s: tokenizer.encode(s).ids
decode = lambda l: tokenizer.decode(l)

# 2. Load the Model
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Hyperparameters MUST match train.py exactly
max_seq_len = 256
model = SimpleLLM(vocab_size, d_model=512, num_heads=8, num_layers=8, max_seq_len=max_seq_len)

# Load the trained brain
# Load the NEW Alpaca brain
try:
    # Use smart_bart_weights.pth to match the larger architecture
    model.load_state_dict(torch.load('smart_bart_weights.pth', map_location=device, weights_only=True))
    print("Successfully loaded Smart Bart trained weights!")
except FileNotFoundError:
    print("Warning: smart_bart_weights.pth not found. Is training still running?")
    
model.to(device)
model.eval() 

# 3. Define the API
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100 # Back up to 100 for longer responses

@app.post("/api/generate")
async def generate_text(request: GenerateRequest):
    # Format the prompt to match training data
    # If the request prompt already has "Instruction:", don't double-wrap it
    if "Instruction:" in request.prompt:
        formatted_prompt = request.prompt
    elif "Input:" in request.prompt:
        # Handle cases where user provides "Input:" in the prompt
        parts = request.prompt.split("Input:", 1)
        instruction = parts[0].strip()
        input_data = parts[1].strip()
        formatted_prompt = f"Instruction: {instruction}\nInput: {input_data}\nResponse: "
    else:
        # Wrap basic chat messages in a clear instruction so the model knows to respond, not guess a task
        formatted_prompt = f"Instruction: You are a friendly, helpful AI named Bartholemew. Respond thoughtfully to the user.\nInput: {request.prompt}\nResponse: "
    
    encoded_prompt = encode(formatted_prompt)
    if len(encoded_prompt) == 0:
        encoded_prompt = [0]
        
    context = torch.tensor([encoded_prompt], dtype=torch.long, device=device)
    
    generated_ids = []
    
    # Generate tokens one by one
    with torch.no_grad():
        for _ in range(request.max_tokens):
            context_cropped = context[:, -max_seq_len:]
            logits = model(context_cropped)
            logits = logits[:, -1, :] 
            
            rep_penalty = 1.2  # Slightly increased repetition penalty
            for token_id in set(generated_ids):
                if logits[0, token_id] < 0:
                    logits[0, token_id] *= rep_penalty
                else:
                    logits[0, token_id] /= rep_penalty

            temperature = 0.8 # Increased temperature for more human-like, creative responses
            logits = logits / temperature
            
            # Top-K sampling: Allows creativity but filters out complete gibberish
            top_k = 40
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            
            # Top-P (Nucleus) sampling: Further refines word choices for natural conversational flow
            top_p = 0.9
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            probs[indices_to_remove] = 0.0
            probs = probs / probs.sum(dim=-1, keepdim=True) # Re-normalize probabilities

            next_token = torch.multinomial(probs, num_samples=1)
            
            # 1. Update context
            context = torch.cat((context, next_token), dim=1)
            
            # 2. Track ONLY the newly generated tokens
            new_id = next_token.item()
            generated_ids.append(new_id)
            
            # 3. Decode ONLY the new text
            current_new_text = decode(generated_ids)
            # print(f"Debug: Generated so far: '{current_new_text}'") # Commented out to avoid too much output
            
            # 4. The "Space-Proof" Stop Trigger
            clean_check_string = current_new_text.replace(" ", "")
            
            if "<|endoftext|>" in clean_check_string or "Instruction:" in clean_check_string or "Response:" in clean_check_string or "Input:" in clean_check_string:
                print(f"Debug: Breaking because of stop trigger in '{current_new_text}'")
                break
            
    # 5. Final Cleanup
    final_response = decode(generated_ids)
    print(f"Debug: Final response before cleanup: '{final_response}'")
    
    # Strip out the exact string fragments the model tries to use when stopping
    final_response = final_response.replace("<|endoftext|>", "")
    final_response = final_response.split("Instruction:")[0] 
    final_response = final_response.split("Response:")[0]
    final_response = final_response.split("Input:")[0]
    
    return {"response": final_response.strip()}
