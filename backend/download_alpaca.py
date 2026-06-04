# Save this as download_alpaca.py
from datasets import load_dataset
import json

def prepare_alpaca():
    print("Downloading Alpaca dataset...")
    dataset = load_dataset("tatsu-lab/alpaca")
    
    # We want to format each entry as: 
    # Instruction: [task] Input: [context] Response: [answer] <|endoftext|>
    formatted_data = []
    
    for entry in dataset['train']:
        instruction = entry['instruction']
        input_text = entry['input']
        output = entry['output']
        
        # Format the block
        prompt = f"Instruction: {instruction}\n"
        if input_text:
            prompt += f"Input: {input_text}\n"
        prompt += f"Response: {output}<|endoftext|>\n\n"
        
        formatted_data.append(prompt)

    # Save to a text file for your training loop
    with open("alpaca_training.txt", "w", encoding="utf-8") as f:
        f.writelines(formatted_data)
    
    print(f"Success! Saved {len(formatted_data)} instruction pairs to alpaca_training.txt")

if __name__ == "__main__":
    prepare_alpaca()
