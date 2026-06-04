import re
import os

def clean_and_boost_persona(file_path):
    print(f"Opening {file_path} for cleaning...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Split the file into individual "Instruction" blocks
    # We look for 'Instruction:' and everything until the next 'Instruction:'
    blocks = re.split(r'\n(?=Instruction:)', content)
    
    cleaned_blocks = []
    persona_blocks = [] # To save identity samples for boosting
    
    identity_keywords = ["Bartholemew", "Tyler Matheny", "Minecraft horses", "Who created you", "What is your name"]

    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        # Ensure the block ends with the stop token
        if not block.endswith("<|endoftext|>"):
            block += "<|endoftext|>"
        
        # Check if this is a persona/identity block
        if any(kw.lower() in block.lower() for kw in identity_keywords):
            persona_blocks.append(block)
            
        cleaned_blocks.append(block)

    # 2. Boost the persona
    # We append the identity samples several times at the end so the model 
    # "finishes" its training focusing on who it is.
    print(f"Found {len(persona_blocks)} identity samples. Boosting them...")
    final_data = cleaned_blocks + (persona_blocks * 5) # Repeat identity 5 times

    # 3. Save the cleaned file
    output_path = file_path # Overwriting the original
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("\n\n".join(final_data))
        
    print(f"Success! {len(cleaned_blocks)} blocks cleaned.")
    print(f"Total blocks now: {len(final_data)} (Identity boosted).")

if __name__ == "__main__":
    train_file = "alpaca_training.txt"
    if os.path.exists(train_file):
        clean_and_boost_persona(train_file)
    else:
        print(f"Error: Could not find {train_file} in the current directory.")
